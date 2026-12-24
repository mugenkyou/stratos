"""Optional torch models. Qwen uses a differentiable probability handoff between LoRA roles."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_sequence

from .environment import View
from .policies import prompt

BACKBONE = "Qwen/Qwen3-1.7B"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class SmallPolicy(nn.Module):
    def __init__(self, recurrent: bool = False):
        super().__init__()
        self.encoder = nn.LSTM(11, 128, batch_first=True) if recurrent else None
        self.value_encoder = nn.LSTM(11, 128, batch_first=True) if recurrent else None
        self.actor = nn.Sequential(
            nn.Linear(128 if recurrent else 11, 128),
            nn.Tanh(),
            *([] if recurrent else [nn.Linear(128, 128), nn.Tanh()]),
            nn.Linear(128, 8),
        )
        self.critic = nn.Sequential(
            nn.Linear(128 if recurrent else 11, 128),
            nn.Tanh(),
            *([] if recurrent else [nn.Linear(128, 128), nn.Tanh()]),
            nn.Linear(128, 1),
        )

    def forward(self, views: list[View], reference=False, diagnosis=True):
        device = next(self.parameters()).device
        if self.encoder is not None and self.value_encoder is not None:
            seq = [torch.tensor([x for x, _ in v.history] + [v.obs], device=device) for v in views]
            packed = pack_sequence(seq, enforce_sorted=False)
            _, (hidden, _) = self.encoder(packed)
            _, (value_hidden, _) = self.value_encoder(packed)
            value_x = value_hidden[-1]
            x = hidden[-1]
        else:
            x = torch.tensor([v.obs for v in views], device=device)
            value_x = x
        logits = self.actor(x)
        # External probe evidence is a logit prior. The network retains its 11-channel input.
        prior = torch.zeros_like(logits)
        if diagnosis:
            from .environment import REPAIR

            for i, v in enumerate(views):
                if v.report:
                    for k, p in v.report["fault_probabilities"].items():
                        prior[i, REPAIR.get(k, 0)] += float(p)
        return (logits + prior)[:, : 8 if diagnosis else 7], self.critic(value_x).flatten(), None


class QwenPolicy(nn.Module):
    def __init__(self, base: Any, tokenizer: Any, critic: bool):
        super().__init__()
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(
            r=16, lora_alpha=16, lora_dropout=0.0, target_modules=TARGETS, bias="none", task_type="CAUSAL_LM"
        )
        self.lm = get_peft_model(base, cfg, adapter_name="diagnostic")
        self.lm.add_adapter("recovery", cfg)
        self.tokenizer = tokenizer
        self.critic = nn.Linear(base.config.hidden_size, 1, device=base.device) if critic else None
        ids = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(8)]
        if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != 8:
            raise ValueError("Expected distinct single-token digits")
        self.register_buffer("digits", torch.tensor([x[0] for x in ids], device=base.device))
        self._select("diagnostic")

    def _select(self, role):
        self.lm.set_adapter(role)
        # PEFT set_adapter freezes the other role. Both must stay in the optimizer.
        for name, param in self.lm.named_parameters():
            if "lora_" in name:
                param.requires_grad_(True)

    def _role(self, views, role, reference, diagnosis, probs=None):
        self._select(role)
        embed = self.lm.get_input_embeddings()
        texts = [prompt(v, role, diagnosis) for v in views]
        batch = self.tokenizer(texts, padding=True, return_tensors="pt", add_special_tokens=False)
        x = embed(batch["input_ids"].to(self.digits.device))
        mask = batch["attention_mask"].to(x.device)
        if probs is not None:
            # Interpolate directions, not just magnitudes, so RMSNorm retains the signal.
            confidence = probs.to(x.dtype).unsqueeze(-1)
            soft = embed(self.digits[:6])[None, :, :] * confidence + embed(self.digits[6]) * (1 - confidence)
            x = torch.cat((x, soft), dim=1)
            mask = torch.cat((mask, mask.new_ones((len(views), 6))), dim=1)
        if x.shape[1] > 512:
            raise ValueError("Paper prompt exceeds 512 tokens")
        positions = (mask.cumsum(1) - 1).clamp_min(0)
        # Skip the full vocabulary projection at every history position.
        with self.lm.disable_adapter() if reference else nullcontext():
            base = self.lm.get_base_model()
            h = base.model(
                inputs_embeds=x, attention_mask=mask, position_ids=positions, use_cache=False
            ).last_hidden_state[:, -1]
            logits = base.lm_head(h).float().index_select(-1, self.digits)
        return logits, h

    def forward(self, views, reference=False, diagnosis=True):
        logits, _ = self._role(views, "diagnostic", reference, diagnosis)
        probs = logits[:, :6].softmax(-1)
        logits, h = self._role(views, "recovery", reference, diagnosis, probs)
        values = self.critic(h.float()).flatten() if self.critic is not None else None
        return logits[:, : 8 if diagnosis else 7], values, probs


def make_model(method: str, device: str = "cpu", precision: str = "nf4", backbone: str = BACKBONE):
    if method in ("mlp-ppo", "lstm-ppo"):
        return SmallPolicy(method == "lstm-ppo").to(device)
    if method not in ("qwen-ppo", "qwen-grpo"):
        raise ValueError(method)
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3ForCausalLM

    if precision == "nf4" and not device.startswith("cuda"):
        raise ValueError("NF4 training requires CUDA. Use --precision fp32 for CPU.")
    tokenizer = AutoTokenizer.from_pretrained(backbone, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs: dict[str, Any] = {"dtype": torch.float32 if precision == "fp32" else torch.float16}
    if precision == "nf4":
        kwargs.update(
            device_map={"": device},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            ),
        )
    base = Qwen3ForCausalLM.from_pretrained(backbone, **kwargs)
    if precision != "nf4":
        base.to(device)
    return QwenPolicy(base, tokenizer, method == "qwen-ppo")

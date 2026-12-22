"""
Language-model controllers, independent of any particular model.

A backend turns a prompt into a Completion. Two controllers use one:
  llm          one call per step: telemetry text in, one command out
  llm_agents   the TITAN pair: a diagnostic agent, then a recovery agent

A failed or unusable reply becomes no_action and is counted in the step log,
so model errors show up in the results instead of being hidden.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Protocol
from urllib.parse import urlsplit

from stratos.agents.diagnostic_agent import DiagnosticAgent
from stratos.agents.memory import Memory
from stratos.agents.recovery_agent import RecoveryAgent
from stratos.contracts import ACTION_NAMES
from stratos.controllers.base import Controller, register_controller
from stratos.interface.llm_interface import parse_command, render_observation


@dataclass
class Completion:
    text: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


class Backend(Protocol):
    name: str    # real model identity, recorded with the run

    def complete(self, prompt: str, seed: Optional[int]) -> Completion: ...


class MockBackend:
    """Scripted replies, for tests and offline runs."""

    def __init__(self, reply: "str | Callable[[str], str]" = "no_action") -> None:
        self.name = "mock"
        self._reply = reply

    def complete(self, prompt, seed=None):
        text = self._reply(prompt) if callable(self._reply) else self._reply
        return Completion(text, len(prompt.split()), len(text.split()))


class OpenAIBackend:
    """
    Any OpenAI-compatible chat endpoint, hosted or local.

    The key is read from the environment variable named by api_key_env and is
    never stored in describe() or a log.
    """

    def __init__(self, model: str, base_url: Optional[str] = None,
                 api_key_env: str = "OPENAI_API_KEY", timeout_s: float = 30.0,
                 max_retries: int = 2, max_tokens: int = 256) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError('This backend needs: pip install "stratos-fdir[llm]"') from exc
        key = os.environ.get(api_key_env)
        if not key and base_url is None:
            raise ValueError(f"Set {api_key_env} or pass base_url for a local server")
        self.name, self._max_tokens = model, max_tokens
        self._client = OpenAI(api_key=key or "local", base_url=base_url,
                              timeout=timeout_s, max_retries=max_retries)

    def complete(self, prompt, seed=None):
        reply = self._client.chat.completions.create(
            model=self.name, messages=[{"role": "user", "content": prompt}],
            temperature=0.0, max_tokens=self._max_tokens, seed=seed,
        )
        usage = reply.usage
        return Completion(reply.choices[0].message.content or "",
                          usage.prompt_tokens if usage else None,
                          usage.completion_tokens if usage else None)


class TransformersBackend:
    """A local Hugging Face model, optionally with a LoRA adapter directory."""

    def __init__(self, model: str, adapter: Optional[str] = None, max_new_tokens: int = 256) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self._torch, self._max_new_tokens = torch, max_new_tokens
        cuda = torch.cuda.is_available()
        self._tokenizer = AutoTokenizer.from_pretrained(adapter or model)
        self._model: Any = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.float16 if cuda else torch.float32,
            device_map="auto" if cuda else None)
        if adapter:
            from peft import PeftModel
            self._model = PeftModel.from_pretrained(self._model, adapter)
        self._model.eval()
        self.name = f"{model}+{os.path.basename(os.path.normpath(adapter))}" if adapter else model

    def complete(self, prompt, seed=None):
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with self._torch.no_grad():
            output = self._model.generate(**inputs, max_new_tokens=self._max_new_tokens, do_sample=False)
        reply = output[0][inputs["input_ids"].shape[1]:]
        return Completion(self._tokenizer.decode(reply, skip_special_tokens=True),
                          int(inputs["input_ids"].shape[1]), len(reply))


BACKENDS: Dict[str, Callable[..., Backend]] = {
    "mock": MockBackend, "openai": OpenAIBackend, "transformers": TransformersBackend,
}


def _check_endpoint(url: Optional[str]) -> None:
    """A manifest from someone else must not be able to send your API key to their server."""
    if url is None or urlsplit(url).hostname in ("localhost", "127.0.0.1", "::1"):
        return
    if url not in os.environ.get("STRATOS_LLM_URLS", "").split(","):
        raise ValueError(f"The API key would be sent to {url}. If you trust it, set STRATOS_LLM_URLS={url}")


class _LLMController(Controller):
    def __init__(self, backend: "str | Backend" = "mock", **backend_params: Any) -> None:
        _check_endpoint(backend_params.get("base_url"))
        self.backend = BACKENDS[backend](**backend_params) if isinstance(backend, str) else backend
        self._seed: Optional[int] = None
        self._decision: Dict[str, Any] = {}

    def reset(self, seed=None):
        self._seed = seed
        self._decision = {}

    def describe(self):
        return {**super().describe(), "model": self.backend.name}

    @property
    def decision(self):
        return self._decision

    def _ask(self, prompt: str) -> str:
        """One model call. Failures are recorded and give an empty reply."""
        d = self._decision
        try:
            reply = self.backend.complete(prompt, self._seed)
        except Exception as exc:  # any provider error; the type is logged, not the message
            d["error"] = type(exc).__name__
            return ""
        for key in ("prompt_tokens", "completion_tokens"):
            if getattr(reply, key) is not None:
                d[key] = d.get(key, 0) + getattr(reply, key)
        return reply.text


@register_controller("llm")
class LLMController(_LLMController):
    """Single-prompt controller."""

    def act(self, obs, info):
        self._decision = {}
        text = self._ask(
            "You control a satellite's fault recovery. Reply with exactly one command.\n"
            f"Commands: {', '.join(ACTION_NAMES)}\n\n"
            f"{render_observation(obs, info.get('diagnosis'), hints=False)}\n\nCommand:"
        )
        command = parse_command(text)
        self._decision["valid_reply"] = command is not None
        return command or "no_action"


@register_controller("llm_agents")
class LLMAgentsController(_LLMController):
    """Diagnostic agent followed by recovery agent, with a five-step memory."""

    def reset(self, seed=None):
        super().reset(seed)
        self.memory = Memory(max_size=5)
        self._last: Optional[tuple] = None
        self._diagnostic, self._recovery = DiagnosticAgent(self._ask), RecoveryAgent(self._ask)

    def act(self, obs, info):
        self._decision = {}
        if self._last is not None:
            diagnosis = info.get("diagnosis")
            self.memory.add(info["step"], *self._last, reward=info.get("reward") or 0.0,
                            hint=diagnosis["top_fault"] if diagnosis else None)
        belief = self._diagnostic.run(obs, self.memory.get())
        plan = self._recovery.run(belief, self.memory.get())
        self._decision.update(
            belief={k: belief[k] for k in ("fault", "severity", "confidence", "reasoning")},
            thought=plan["thought"], valid_reply=plan["valid"],
        )
        self._last = (belief["fault"], plan["action"])
        return plan["action"]

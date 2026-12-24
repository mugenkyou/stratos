"""Paper contract tests, including an offline tiny Qwen forward and backward pass."""

import json
from copy import deepcopy

import numpy as np
import pytest

from stratos.cli import main
from stratos.paper.environment import HELD, PaperEnv, penalties, reward_terms
from stratos.paper.evaluate import episode, scenarios, summarize, wilson
from stratos.paper.policies import parse, prompt


def test_paired_split_and_holdout():
    for seed in (42, 43, 44):
        draws = scenarios(seed, 500)
        assert len(set(draws)) == 500 and sum(x[1] for x in draws) == 240
        for scenario, held in draws[:25]:
            e = PaperEnv(scenario, withheld=held)
            assert 0.5 <= e.initial["soc"] <= 0.95 and 0.2 <= e.initial["temperature"] <= 0.9
            assert 0.1 <= e.rho <= 0.5 and len(e.latent) == 13 and len(e.view.obs) == 11
            assert bool(set(HELD) & e.levels.keys()) == held
            assert 1 <= len(e.levels) <= 4 and all(1 <= v <= 3 for v in e.levels.values())
            assert e.view == PaperEnv(scenario, withheld=held).view
            train = PaperEnv(scenario, training=True)
            while not train.done:
                assert not set(HELD) & train.levels.keys()
                assert train.injector.get_telemetry_noise(train.t) is None
                train.step(0)


def test_branch_order_and_no_truth_in_prompts():
    env = PaperEnv(100)
    before = deepcopy(env)
    values = [env.branch_reward(i) for i in range(8)]
    assert [env.branch_reward(i) for i in reversed(range(8))] == values[::-1]
    assert env.t == 0 and env.view == before.view
    assert env.step(7) == before.step(7)
    assert env.view.report and "truth" not in env.view.report
    assert sum(env.view.report["fault_probabilities"].values()) == pytest.approx(1)
    assert "fault_probabilities" in prompt(env.view, "diagnostic")
    assert "fault_probabilities" not in prompt(env.view, "recovery")
    assert "_flag" not in prompt(env.view, "diagnostic")
    assert parse("do not reset") == 0 and parse("ACTION: reset") == 1


def test_eq1_and_semantics():
    e = PaperEnv(100)
    assert penalties(e.state, {"power": 2, "thermal": 1}, 4) == (True, True)
    t = reward_terms(e.state, 3, 0, 0, 7, False, True, True)
    assert t["escalation"] == -1.5 and t["severity"] == -3
    assert t["failure"] == -30 and t["cost"] == pytest.approx(-0.0175) and t["misuse"] == -0.5
    assert reward_terms(e.state, 3, 3, 0, 0, False, False, False)["escalation"] == 0
    e.state.battery_soc = 0.01
    assert e.step(0)["failed"]
    e = PaperEnv(100, horizon=1)
    e.step(4)
    assert (e.state.voltage, e.state.current_draw) == (0.85, 0.40)
    with pytest.raises(RuntimeError):
        e.step(0)


def test_ablations_and_fixed_noise():
    e = PaperEnv(100, diagnosis=False, history=False)
    with pytest.raises(ValueError):
        e.step(7)
    e.step(0)
    assert not e.view.history
    e = PaperEnv(100, noise=0)
    noisy = PaperEnv(100, noise=1)
    assert e.step(7)["report"] != noisy.step(7)["report"]
    assert e.latent == noisy.latent
    for _ in range(5):
        if not e.done:
            e.step(0)
    assert len(e.view.history) == 5


def test_metrics_and_cli(tmp_path):
    assert wilson(0, 0) is None and wilson(1404, 1500) == pytest.approx([0.922466, 0.947306], abs=1e-6)
    rows = [dict(episode(PaperEnv(i, horizon=2), "noop"), seed=i) for i in (42, 43)]
    assert summarize(rows)["repaired_fraction"] == 0
    assert 0 < summarize(rows)["mean"] < 1
    assert main(["paper", "evaluate", "--method", "random", "--episodes", "2", "--out", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "random/summary.json").read_text())
    assert summary["episodes"] == 6 and summary["withheld"]["n"] == 3
    assert main(["paper", "evaluate", "--method", "random", "--out", str(tmp_path)]) == 2


def test_objectives():
    torch = pytest.importorskip("torch")
    from stratos.paper.train import advantages, grpo_loss, surrogate, targets

    assert targets([1.0, 2.0], [0.0, 0.0], [True, True], 10) == [1.0, 2.0]
    assert advantages(torch.ones(1, 4)).sum() == 0
    assert surrogate(torch.tensor([1.0]), torch.zeros(1), torch.ones(1)).item() == pytest.approx(1.2)
    logits = torch.zeros(1, 2, requires_grad=True)
    loss = grpo_loss(
        logits,
        torch.full((1, 4), -np.log(2)),
        torch.zeros_like(logits),
        torch.tensor([[0, 1, 0, 1]]),
        torch.tensor([[1.0, 0.0, 1.0, 0.0]]),
    )
    loss.backward()
    assert logits.grad[0, 0] < 0 and logits.grad[0, 1] > 0


@pytest.mark.parametrize("method", ["mlp-ppo", "lstm-ppo", "qwen-ppo", "qwen-grpo"])
def test_train_reload(method, tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    args = ["--method", method, "--seeds", "42", "--precision", "fp32", "--horizon", "3"]
    if method.startswith("qwen"):
        pytest.importorskip("peft")
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

        from stratos.paper.models import QwenPolicy

        tokenizer = Tokenizer(
            models.WordLevel({str(i): i for i in range(10)} | {"[UNK]": 10, "[PAD]": 11}, unk_token="[UNK]")
        )
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", padding_side="left"
        )
        cfg = Qwen3Config(
            vocab_size=12,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        )
        base = Qwen3ForCausalLM(cfg)
        dest = tmp_path / "tiny"
        base.save_pretrained(dest)
        tok.save_pretrained(dest)
        policy = QwenPolicy(base, tok, False)
        out, _, probs = policy([PaperEnv(1).view])
        assert probs.shape == (1, 6) and out.shape == (1, 8)
        out.sum().backward()
        for role in ("diagnostic", "recovery"):
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for k, p in policy.named_parameters() if role in k)
        args += ["--backbone", str(dest)]
    assert main(["paper", "train", *args, "--prompts", "4", "--out", str(tmp_path)]) == 0
    ck = torch.load(tmp_path / method / "seed-42.pt", map_location="cpu", weights_only=True)
    assert ck["interactions"] == (16 if method == "qwen-grpo" else 4)
    assert ck["updates"] == (1 if method == "qwen-grpo" else 4)
    assert (
        main(
            [
                "paper",
                "evaluate",
                *args,
                "--episodes",
                "2",
                "--checkpoints",
                str(tmp_path),
                "--out",
                str(tmp_path / "out"),
            ]
        )
        == 0
    )


def test_architecture_and_protocol_dimensions():
    pytest.importorskip("torch")
    from stratos.paper.models import SmallPolicy

    for recurrent, target in ((False, 40000), (True, 180000)):
        model = SmallPolicy(recurrent)
        assert sum(p.numel() for p in model.parameters()) == pytest.approx(target, rel=0.10)
        assert model([PaperEnv(0).view], diagnosis=False)[0].shape == (1, 7)


def test_report_reads_measured_rows(tmp_path):
    pytest.importorskip("matplotlib")
    from stratos.paper.report import generate, read_run

    assert main(["paper", "evaluate", "--method", "heuristic", "--episodes", "2", "--out", str(tmp_path)]) == 0
    generate(tmp_path)
    assert (tmp_path / "recovery.png").stat().st_size > 0
    summary = tmp_path / "heuristic" / "summary.json"
    data = json.loads(summary.read_text())
    data["mean"] = -1
    summary.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Metric mismatch"):
        read_run(summary.parent)

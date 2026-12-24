"""Run with python -m stratos.paper --help."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .environment import SEEDS, WEIGHTS
from .evaluate import evaluate
from .policies import METHODS


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["train", "evaluate", "study"])
    p.add_argument("--method", choices=(*METHODS, "all"), default="all")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--prompts", type=int, default=500)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--noise", type=float, default=0.2)
    p.add_argument("--no-history", action="store_true")
    p.add_argument("--no-diagnosis", action="store_true")
    p.add_argument("--variant", choices=WEIGHTS, default="default")
    p.add_argument("--device", default="cpu")
    p.add_argument("--precision", choices=["nf4", "fp16", "fp32"], default="nf4")
    p.add_argument("--backbone", default="Qwen/Qwen3-1.7B")
    p.add_argument("--checkpoints", default="runs/paper-models")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0 or min(args.episodes, args.horizon) < 1:
        p.error("expected distinct nonnegative seeds and positive episode counts and horizons")
    methods = METHODS if args.method == "all" else (args.method,)
    if args.task == "study" and (
        args.method != "all" or args.no_history or args.no_diagnosis or args.variant != "default" or args.noise != 0.2
    ):
        p.error("study sets methods, ablations, weights and noise automatically")
    if args.task == "train":
        from .train import train

        if args.method not in METHODS[3:]:
            p.error("select one learned method")
        for seed in args.seeds:
            print(train(args, seed))
    elif args.task == "evaluate":
        for m in methods:
            if m in METHODS[3:]:
                for seed in args.seeds:
                    path = Path(args.checkpoints) / m / f"seed-{seed}.pt"
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing checkpoint {path}. Train this method first.")
        results = {m: evaluate(args, m) for m in methods}
        if "qwen-grpo" in results:
            for result in results.values():
                result["grpo_minus_method"] = {
                    s: results["qwen-grpo"]["seed_means"][s] - v for s, v in result["seed_means"].items()
                }
        (Path(args.out) / "comparison.json").write_text(json.dumps(results, indent=2))
        print(json.dumps({m: r["mean"] for m, r in results.items()}))
    else:
        # One factor at a time. Reward sensitivity requires separately trained weights.
        for noise in (0.0, 0.1, 0.2, 0.3, 0.4):
            for m in ("qwen-grpo", "qwen-ppo"):
                evaluate(argparse.Namespace(**{**vars(args), "noise": noise, "out": f"{args.out}/noise-{noise}"}), m)
        for flag in ("no_history", "no_diagnosis"):
            evaluate(argparse.Namespace(**{**vars(args), flag: True, "out": f"{args.out}/{flag}"}), "qwen-grpo")
        for variant in WEIGHTS.keys() - {"default"}:
            evaluate(
                argparse.Namespace(
                    **{
                        **vars(args),
                        "variant": variant,
                        "out": f"{args.out}/{variant}",
                        "checkpoints": f"{args.checkpoints}/{variant}",
                    }
                ),
                "qwen-grpo",
            )


if __name__ == "__main__":
    main()

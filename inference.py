"""
Run the three missions with a language model or a trivial baseline.

    python inference.py --model noop
    python inference.py --model random --seed 7
    OPENAI_API_KEY=... python inference.py --model openai --model-name gpt-4o-mini
    python inference.py --model transformers --model-name Qwen/Qwen3-1.7B

Prints [START], [STEP] and [END] lines per mission, then the scores next to a
no-action run on the same seed. A mission score is not a recovery rate; use
the benchmark runner to measure recovery.
"""

from __future__ import annotations

import argparse
import random
import sys
from typing import Callable

from stratos.contracts import ACTION_NAMES
from stratos.controllers.llm import OpenAIBackend, TransformersBackend
from stratos.evaluation import run_task_with_trajectory
from stratos.tasks import available_task_names, resolve_task_bundle


def build_model(args: argparse.Namespace) -> tuple[str, Callable[[str], str]]:
    if args.model == "noop":
        return "noop", lambda prompt: "no_action"
    if args.model == "random":
        rng = random.Random(args.seed)
        return "random", lambda prompt: rng.choice(ACTION_NAMES)
    if not args.model_name:
        sys.exit("--model-name is required for this model type")
    if args.model == "openai":
        backend = OpenAIBackend(args.model_name, base_url=args.base_url)
    else:
        backend = TransformersBackend(args.model_name, adapter=args.adapter)
    return backend.name, lambda prompt: backend.complete(prompt, args.seed).text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", choices=["noop", "random", "openai", "transformers"], default="noop")
    parser.add_argument("--model-name", help="model ID for openai or transformers")
    parser.add_argument("--base-url", help="OpenAI-compatible server, e.g. http://localhost:8000/v1")
    parser.add_argument("--adapter", help="LoRA adapter directory for transformers")
    args = parser.parse_args()
    name, model = build_model(args)

    rows = []
    for alias in available_task_names():
        task = resolve_task_bundle(alias).task
        print(f"[START] task={alias} model={name} seed={args.seed}")
        score, trajectory = run_task_with_trajectory(alias, model, args.seed)
        for i, (action, reward, done) in enumerate(
                zip(trajectory.actions, trajectory.rewards, trajectory.dones), start=1):
            print(f"[STEP] step={i} action={action} reward={reward:.2f} done={str(done).lower()}")
        outcome = task.evaluate(trajectory.to_grader_records())
        success = outcome["success"] and outcome["constraints_ok"]
        print(f"[END] success={str(success).lower()} steps={trajectory.step_count} score={score:.4f}")
        baseline, _ = run_task_with_trajectory(alias, lambda prompt: "no_action", args.seed)
        rows.append((alias, score, baseline))

    print(f"\n{'mission':<8} {'score':>7} {'no-action':>10} {'difference':>11}", file=sys.stderr)
    for alias, score, baseline in rows:
        print(f"{alias:<8} {score:>7.3f} {baseline:>10.3f} {score - baseline:>+11.3f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

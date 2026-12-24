"""Paired evaluation and reporting from episode and decision logs."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from stratos.environment.diagnosis import FAULT_CLASSES
from stratos.graders.grader_hard import grade_hard

from .environment import GAMMA, PaperEnv
from .policies import baseline


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    p = k / n
    center = p + z * z / (2 * n)
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return [(center + i * radius) / (1 + z * z / n) for i in (-1, 1)]


def scenarios(seed, count):
    """Stratified split per independent training seed, identical for all methods."""
    order = np.random.default_rng([seed, 888]).permutation(count)
    return [(seed * 1000000 + i, bool(order[i] < round(0.48 * count))) for i in range(count)]


def episode(env, method, model=None):
    rng = np.random.default_rng([env.seed, 777])
    initial_state = env.state.as_dict()
    logs = []
    while not env.done:
        view = env.view
        start = time.perf_counter()
        probabilities = None
        if model is None:
            action = baseline(method, view, rng, env.diagnosis)
        else:
            import torch

            with torch.no_grad():
                logits, _, prediction = model([view], diagnosis=env.diagnosis)
                action = int(logits.argmax(-1).item())
                if prediction is not None:
                    probabilities = prediction[0].tolist()
        ms = (time.perf_counter() - start) * 1000
        row = env.step(action)
        row.update(latency_ms=ms, observation=view.obs, probabilities=probabilities)
        logs.append(row)
    failed = logs[-1]["failed"]
    return dict(
        method=method,
        scenario=env.seed,
        initial=env.initial,
        withheld=env.withheld,
        initial_state=initial_state,
        score=grade_hard([{"state": initial_state}, *logs], env.horizon),
        repaired_fraction=env.repairs / env.incidents,
        success=not failed and not env.levels,
        survival=not failed,
        catastrophe=failed,
        discounted_return=sum(GAMMA**i * v["reward"] for i, v in enumerate(logs)),
        steps=logs,
    )


def ratio(n, d):
    return n / d if d else None


def summarize(rows):
    if not rows:
        raise ValueError("empty evaluation")
    seeds = sorted({r["seed"] for r in rows})
    means = [float(np.mean([r["score"] for r in rows if r["seed"] == s])) for s in seeds]
    metrics = dict(
        episodes=len(rows),
        seed_means=dict(zip(seeds, means)),
        mean=float(np.mean(means)),
        sd=float(np.std(means, ddof=1)) if len(seeds) > 1 else None,
    )
    for key in ("success", "survival", "catastrophe"):
        k = sum(r[key] for r in rows)
        metrics[key] = dict(count=k, rate=k / len(rows), wilson95=wilson(k, len(rows)))
    for label in ("seen", "withheld"):
        cohort = [r["score"] for r in rows if r["withheld"] == (label == "withheld")]
        metrics[label] = dict(n=len(cohort), score=ratio(sum(cohort), len(cohort)))
    steps = [t for r in rows for t in r["steps"]]
    metrics["repaired_fraction"] = sum(r["repaired_fraction"] for r in rows) / len(rows)
    metrics["actions"] = len(steps)
    for key in ("unsafe", "contraindicated", "latency_ms"):
        metrics[key] = sum(t[key] for t in steps) / len(steps)
    metrics["calls_per_episode"] = sum(t["action"] == "diagnose" for t in steps) / len(rows)
    tagged = [t for t in steps if t["probabilities"] is not None]
    if tagged:
        predicted = np.array([t["probabilities"] for t in tagged])
        order = np.sort(predicted, axis=1)
        ambiguous = (order[:, -1] - order[:, -2]) < 0.15
        truth = np.array([[k in (t["active"] or {"none": 1}) for k in FAULT_CLASSES] for t in tagged])
        picked = np.eye(len(FAULT_CLASSES), dtype=bool)[predicted.argmax(1)]
        tp = (truth & picked).sum(0)
        metrics["macro_f1"] = float(np.mean(2 * tp / np.maximum(1, truth.sum(0) + picked.sum(0))))
        metrics["accuracy"] = float((truth & picked).any(1).mean())
        calls = np.array([t["action"] == "diagnose" for t in tagged])
        for label, mask in (("ambiguous", ambiguous), ("unambiguous", ~ambiguous), ("healthy", truth[:, 0])):
            metrics[label] = dict(n=int(mask.sum()), diagnosis_rate=ratio(int(calls[mask].sum()), int(mask.sum())))
    return metrics


def evaluate(args, method):
    import hashlib

    destination = Path(args.out) / method
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    profiles = []
    for seed in args.seeds:
        model = None
        profile = dict(seed=seed)
        if method.endswith(("ppo", "grpo")):
            import torch

            from .train import checkpoint, load_model

            path = checkpoint(args.checkpoints, method, seed)
            model = load_model(path, method, seed, args.device, args.precision, args.backbone, args.variant)
            profile.update(
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            )
            if method.startswith("qwen"):
                profile["adapter_parameters"] = {
                    role: sum(p.numel() for k, p in model.named_parameters() if role in k and p.requires_grad)
                    for role in ("diagnostic", "recovery")
                }
            if args.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(args.device)
                profile["gpu"] = torch.cuda.get_device_name(args.device)
        if model is not None:
            import torch

            with torch.no_grad():
                model([PaperEnv(0).view], diagnosis=not args.no_diagnosis)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(args.device)
        with (destination / f"seed-{seed}.jsonl").open("x") as log:
            for scenario, held in scenarios(seed, args.episodes):
                env = PaperEnv(
                    scenario,
                    withheld=held,
                    history=not args.no_history,
                    diagnosis=not args.no_diagnosis,
                    noise=args.noise,
                    variant=args.variant,
                    horizon=args.horizon,
                )
                row = episode(env, method, model)
                row["seed"] = seed
                print(json.dumps(row, allow_nan=False), file=log)
                rows.append(row)
        if model is not None and args.device.startswith("cuda"):
            profile["peak_bytes"] = torch.cuda.max_memory_allocated(args.device)
        profiles.append(profile)
        del model
    summary = summarize(rows)
    summary.update(profiles=profiles, settings=vars(args), method=method)
    (destination / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary

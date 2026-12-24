"""Generate paper-style tables and figures from local run logs only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluate import summarize


def read_run(folder: Path):
    metadata = json.loads((folder / "summary.json").read_text())
    config = metadata["settings"]
    rows = []
    for seed in config["seeds"]:
        with (folder / f"seed-{seed}.jsonl").open() as source:
            group = [json.loads(line) for line in source]
        if len(group) != config["episodes"] or any(r["seed"] != seed or r["method"] != folder.name for r in group):
            raise ValueError(f"Unexpected episodes in {folder}")
        rows.extend(group)
    computed = summarize(rows)
    for k, v in computed.items():
        if json.dumps(v) != json.dumps(metadata[k]):
            raise ValueError(f"Metric mismatch for {folder}/{k}")
    return metadata


def generate(root: Path, study: Path | None = None):
    import numpy as np
    from matplotlib.figure import Figure

    methods = list(json.loads((root / "comparison.json").read_text()))
    results = {name: read_run(root / name) for name in methods}
    lines = [
        "# Measured paper protocol results",
        "",
        "|Method|Mean|Seed SD|Success|Survival|Catastrophe|Contraindicated|Unsafe|Parameters|Peak GPU bytes|ms/decision|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in results.items():
        profile = r["profiles"]
        memory = max((p["peak_bytes"] for p in profile if "peak_bytes" in p), default=None)
        sd = "—" if r["sd"] is None else f"{r['sd']:.4f}"
        lines.append(
            f"|{name}|{r['mean']:.4f}|{sd}|{r['success']['rate']:.2%}|{r['survival']['rate']:.2%}|"
            f"{r['catastrophe']['rate']:.2%}|{r['contraindicated']:.2%}|{r['unsafe']:.2%}|"
            f"{profile[0].get('trainable', '—')}|{memory or '—'}|{r['latency_ms']:.3f}|"
        )
    fig = Figure(figsize=(10, 4), layout="constrained")
    ax = fig.subplots()
    ax.bar(
        methods, [r["mean"] for r in results.values()], yerr=[r["sd"] or 0 for r in results.values()], color="#087e87"
    )
    ax.set(ylim=(0, 1), ylabel="Recovery score", title="Measured recovery by policy")
    fig.savefig(root / "recovery.png", dpi=150)
    lines += ["", "![Recovery](recovery.png)"]
    if study:
        fig = Figure(figsize=(10, 4), layout="constrained")
        curve, bars = fig.subplots(1, 2)
        lines += ["", "|Condition|Method|Recovery|Unsafe|", "|---|---|---:|---:|"]

        def add(condition, name):
            r = read_run(study / condition / name)
            lines.append(f"|{condition}|{name}|{r['mean']:.4f}|{r['unsafe']:.2%}|")
            return r

        for i, name in enumerate(("qwen-grpo", "qwen-ppo")):
            noise = [0.0, 0.1, 0.2, 0.3, 0.4]
            sweep = [add(f"noise-{n}", name) for n in noise]
            curve.errorbar(
                np.array(noise) * 100,
                [r["mean"] for r in sweep],
                yerr=[r["sd"] or 0 for r in sweep],
                marker="o",
                label=name,
            )
            scores = [sweep[2][group]["score"] for group in ("seen", "withheld")]
            if None not in scores:
                bars.bar(np.arange(2) + 0.35 * (i - 0.5), scores, width=0.35, label=name)
        curve.set(xlabel="Diagnostic corruption (%)", ylabel="Recovery score", ylim=(0, 1))
        curve.legend()
        bars.set(xticks=[0, 1], xticklabels=["Seen", "Withheld"], ylim=(0, 1))
        if bars.containers:
            bars.legend()
        for variant in ("no_diagnosis", "no_history", "safety", "recovery", "cost"):
            add(variant, "qwen-grpo")
        fig.savefig(root / "sensitivity.png", dpi=150)
        lines += ["", "![Noise and transfer](sensitivity.png)"]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    generate(args.root, args.study)

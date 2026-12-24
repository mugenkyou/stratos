"""On-policy paper trainers. Checkpoints contain trainable tensors only."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch.distributions import Categorical

from .environment import GAMMA, PaperEnv
from .models import make_model

GROUP = 4
CLIP = 0.2
BETA = 0.04
EPS = 1e-8
BATCH = 2
ACCUM = 2


def advantages(rewards):
    return (rewards - rewards.mean(-1, keepdim=True)) / (rewards.std(-1, unbiased=False, keepdim=True) + EPS)


def surrogate(logp, old, adv):
    ratio = (logp - old).exp()
    return torch.minimum(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv)


def grpo_loss(logits, old, reference, actions, rewards):
    """Eqs. 2 and 3, exact categorical KL over the bounded command vocabulary."""
    dist = Categorical(logits=logits)
    logp = dist.logits.gather(1, actions)
    kl = torch.distributions.kl_divergence(dist, Categorical(logits=reference))
    return -(surrogate(logp, old, advantages(rewards)).mean(1) - BETA * kl).mean()


def targets(rewards, values, done, bootstrap):
    gae = 0.0
    returns = []
    for r, v, end in reversed(list(zip(rewards, values, done))):
        mask = GAMMA * (1 - int(end))
        gae = r + mask * bootstrap - v + mask * 0.95 * gae
        returns.append(gae + v)
        bootstrap = v
    return returns[::-1]


def checkpoint(root, method, seed):
    return Path(root) / method / f"seed-{seed}.pt"


def load_model(path, method, seed, device, precision, backbone, variant):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["method"], ck["seed"], ck["backbone"]) != (method, seed, backbone):
        raise ValueError("checkpoint identity mismatch")
    if ck["options"]["variant"] != variant:
        raise ValueError("checkpoint reward variant mismatch")
    model = make_model(method, device, precision, backbone)
    params = {k for k, v in model.named_parameters() if v.requires_grad}
    if params != set(ck["weights"]):
        raise ValueError("missing or unexpected trainable tensors")
    model.load_state_dict(ck["weights"], strict=False)
    return model.eval()


def train(args, seed):
    torch.manual_seed(seed)
    method = args.method
    grpo = method == "qwen-grpo"
    path = checkpoint(args.out, method, seed)
    if path.exists() or path.with_suffix(".jsonl").exists():
        raise FileExistsError(f"Choose a new output directory for {path}")
    model = make_model(method, args.device, args.precision, args.backbone)
    path.parent.mkdir(exist_ok=True, parents=True)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    optim = torch.optim.AdamW(params.values(), lr=5e-6 if method.startswith("qwen") else 3e-4)
    interactions = updates = episodes = 0
    env = None
    prompts = args.prompts
    if prompts < 4 or prompts % 4:
        raise ValueError("prompts must be a positive multiple of four")
    options = dict(
        training=True,
        noise=args.noise,
        history=not args.no_history,
        diagnosis=not args.no_diagnosis,
        horizon=args.horizon,
        variant=args.variant,
    )
    with path.with_suffix(".jsonl").open("x") as log:
        for start in range(0, prompts, 4):
            views, acts, old, rewards, values, ends = [], [], [], [], [], []
            for i in range(4):
                if env is None or env.done:
                    episodes += 1
                    env = PaperEnv(
                        seed * 100000 + episodes, max_initial=1 + min(2, 3 * (start + i) // prompts), **options
                    )
                views.append(env.view)
                with torch.no_grad():
                    logits, value, _ = model([env.view], diagnosis=env.diagnosis)
                    policy = Categorical(logits=logits[0])
                    actions = policy.sample((GROUP if grpo else 1,))
                    old.append(policy.log_prob(actions))
                    acts.append(actions)
                    if value is not None:
                        values.append(value.item())
                # The first sample drives the live trajectory. Others fork its pre-action state.
                ids = actions.tolist()
                rest = [env.branch_reward(a) for a in ids[1:]]
                transition = env.step(ids[0])
                rewards.append([transition["reward"], *rest])
                ends.append(env.done)
                interactions += len(ids)
                print(
                    json.dumps(
                        dict(
                            prompt=start + i,
                            episode_seed=env.seed,
                            view=asdict(views[-1]),
                            step=env.t,
                            actions=ids,
                            rewards=rewards[-1],
                            old_logp=old[-1].tolist(),
                        )
                    ),
                    file=log,
                )
            a = torch.stack(acts)
            prior = torch.stack(old)
            r = torch.tensor(rewards, device=a.device)
            if not grpo:
                with torch.no_grad():
                    bootstrap = 0.0 if env.done else model([env.view], diagnosis=env.diagnosis)[1].item()
                returns = r.new_tensor(targets(r.flatten().tolist(), values, ends, bootstrap))
                adv = advantages(returns - r.new_tensor(values))
            for _ in range(1 if grpo else 4):
                optim.zero_grad()
                total = 0.0
                for j in range(ACCUM):
                    b = slice(j * BATCH, (j + 1) * BATCH)
                    if grpo:
                        with torch.no_grad():
                            ref = model(views[b], reference=True, diagnosis=env.diagnosis)[0]
                    logits, v, _ = model(views[b], diagnosis=env.diagnosis)
                    if grpo:
                        loss = grpo_loss(logits, prior[b], ref, a[b], r[b])
                    else:
                        dist = Categorical(logits=logits)
                        gain = surrogate(dist.log_prob(a[b, 0]), prior[b, 0], adv[b])
                        loss = -gain.mean() + 0.5 * (v - returns[b]).square().mean() - 0.01 * dist.entropy().mean()
                    (loss / ACCUM).backward()
                    total += loss.item() / ACCUM
                torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
                optim.step()
                updates += 1
                print(json.dumps(dict(update=updates, interactions=interactions, loss=total)), file=log, flush=True)
    torch.save(
        dict(
            method=method,
            seed=seed,
            backbone=args.backbone,
            precision=args.precision,
            options=options,
            updates=updates,
            interactions=interactions,
            weights={n: v.detach().cpu() for n, v in params.items()},
        ),
        path,
    )
    return str(path)

"""Training-dynamics probes: per-group optimizer statistics and the gradient conflict between loss terms.
Both return {metric name: 0-d tensor or float} for the trainer to log; no host sync of their own."""

import torch
import torch.nn.functional as F


def optimizer_stats(optimizer) -> dict:
    """Per AdamW group: lr, gradient norm and the TRUE update ratio ||lr * (m_hat / (sqrt(v_hat) + eps) + wd * w)||
    / ||w|| of the step about to be taken (before clipping), plus the global gradient norm."""
    logs, total_sq = {}, None
    for group in optimizer.param_groups:
        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            continue
        grads = [p.grad for p in params]
        lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
        b1, b2 = group["betas"]
        gsq = torch.stack(torch._foreach_norm(grads)).pow(2).sum()
        wsq = torch.stack(torch._foreach_norm(params)).pow(2).sum()
        total_sq = gsq if total_sq is None else total_sq + gsq
        # the update AdamW is about to apply, from the state of the previous step
        state = [optimizer.state[p] for p in params]
        if all("exp_avg" in s for s in state):
            t = float(state[0]["step"]) + 1
            m = torch._foreach_add(torch._foreach_mul([s["exp_avg"] for s in state], b1), grads, alpha=1 - b1)  # fmt: skip
            v = torch._foreach_mul([s["exp_avg_sq"] for s in state], b2)
            torch._foreach_addcmul_(v, grads, grads, value=1 - b2)
            denom = torch._foreach_sqrt(torch._foreach_div(v, 1 - b2**t))
            torch._foreach_add_(denom, eps)
            upd = torch._foreach_div(torch._foreach_div(m, 1 - b1**t), denom)
            torch._foreach_add_(upd, params, alpha=wd)
            usq = torch.stack(torch._foreach_norm(upd)).pow(2).sum()
            logs[f"train/optim/{group['name']}/updratio"] = lr * usq.sqrt() / wsq.sqrt().clamp_min(1e-12)  # fmt: skip
        logs[f"train/optim/{group['name']}/lr"] = lr
        logs[f"train/optim/{group['name']}/gradnorm"] = gsq.sqrt()
    logs["train/optim/grad_global"] = total_sq.sqrt()
    return logs


def grad_conflict(weighted: dict, params: list) -> dict:
    """Per-term gradient norm and pairwise cosine over `params` for the weighted loss terms {name: scalar};
    runs before the backward (retains the graph)."""
    vectors = {}
    for name, term in weighted.items():
        if term.grad_fn is None:
            continue
        grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)  # fmt: skip
        vectors[name] = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(grads, params, strict=True)])  # fmt: skip
    logs = {f"train/loss_{n}/grad": v.norm() for n, v in vectors.items()}
    names = list(vectors)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            logs[f"train/gradcos/{a}__{b}"] = F.cosine_similarity(vectors[a], vectors[b], dim=0)  # fmt: skip
    return logs

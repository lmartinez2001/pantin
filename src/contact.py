"""Contact descriptor of a part moved along its own screw against the rest of the object, for the barrier.

A part P_k is moved by offset u in flow units (u * pi about the screw line on a hinge, u along the unit
direction on a slide; the units of `roots_to_extents`) and compared with the rest of the cloud Q by nearest
neighbour. Q points within `band` of P_k at u = 0 (the hinge, the rail, the closed face) are dropped, so the
descriptor reads new contact, and it is returned relative to u = 0. Training and inference share this code and
the sample sizes, since the quantiles depend on them. No gradient: it is an input to the barrier, not a target.
"""

import math

import torch

N_FEATURES = 6
PART_POINTS = 256
REST_POINTS = 4096


def _group_samples(points, normals, member, other, generator=None):
    """Random part and rest samples per group, without replacement; points, normals (N, 3); member, other
    (G, N) bool -> part (G, M, 3), part_valid (G, M), rest (G, R, 3), rest_n (G, R, 3), rest_valid (G, R)."""
    G, N = member.shape
    keys = torch.rand(G, N, device=points.device, generator=generator)  # (G, N)
    M, R = min(PART_POINTS, N), min(REST_POINTS, N)
    k_part = torch.where(member, keys, torch.full_like(keys, -1.0)).topk(
        M, dim=1
    )  # (G, M)
    k_rest = torch.where(other, keys, torch.full_like(keys, -1.0)).topk(
        R, dim=1
    )  # (G, R)
    return (
        points[k_part.indices],
        k_part.values >= 0,
        points[k_rest.indices],
        normals[k_rest.indices],
        k_rest.values >= 0,
    )


def object_groups(points, normals, part_ids, n_parts, generator=None):
    """Batched training form: points, normals (B, N, 3); part_ids (B, N) in [0, n_parts) -> the samples of
    `_group_samples` for the G = B * n_parts groups, the rest drawn from the same object only."""
    B = points.shape[0]
    parts = torch.arange(n_parts, device=points.device)
    member = part_ids.unsqueeze(1) == parts.view(1, n_parts, 1)  # (B, P, N)
    out = [
        _group_samples(points[b], normals[b], member[b], ~member[b], generator)
        for b in range(B)  # B <= 4 objects per GPU
    ]
    return tuple(torch.cat(t, dim=0) for t in zip(*out))


def label_groups(points, normals, labels, n_parts, generator=None):
    """Inference form: one object, points, normals (N, 3); labels (N,) in [0, n_parts)."""
    member = labels.unsqueeze(0) == torch.arange(n_parts, device=points.device).view(
        n_parts, 1
    )  # (P, N)
    return _group_samples(points, normals, member, ~member, generator)


def screw_motion(part, xi, centroid, u, angular_ratio=1.0 / 3.0):
    """Move part (G, M, 3) by offsets u (G, S) along the screws xi (G, 6) -> (G, S, M, 3).

    Revolute iff |omega| > angular_ratio * |m(centroid)| (the rule of `classify_part_joint_types`): rotation
    by u * pi about the line through omega x v / |omega|^2 along omega. Else a slide by u along v / |v|.
    """
    omega, v = xi[:, :3], xi[:, 3:]  # (G, 3)
    w2 = (omega * omega).sum(-1, keepdim=True).clamp_min(1e-12)  # (G, 1)
    revolute = omega.norm(dim=-1) > angular_ratio * (
        v + torch.cross(omega, centroid, dim=-1)
    ).norm(dim=-1)  # (G,)
    k = omega / w2.sqrt()  # (G, 3)
    anchor = torch.cross(omega, v, dim=-1) / w2  # (G, 3)
    rel = (part - anchor.unsqueeze(1)).unsqueeze(1)  # (G, 1, M, 3)
    a = (u * math.pi).unsqueeze(-1).unsqueeze(-1)  # (G, S, 1, 1)
    k4 = k.view(-1, 1, 1, 3)
    kxr = torch.cross(k4.expand_as(rel), rel, dim=-1)  # (G, 1, M, 3)
    kdr = (rel * k4).sum(-1, keepdim=True)  # (G, 1, M, 1)
    rotated = (
        rel * a.cos()
        + kxr * a.sin()
        + k4 * kdr * (1 - a.cos())
        + anchor.view(-1, 1, 1, 3)
    )  # (G, S, M, 3)
    direction = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)  # (G, 3)
    slid = part.unsqueeze(1) + u.unsqueeze(-1).unsqueeze(-1) * direction.view(
        -1, 1, 1, 3
    )  # (G, S, M, 3)
    return torch.where(revolute.view(-1, 1, 1, 1), rotated, slid)


def _features(moved, part_valid, rest, rest_n, rest_valid, near=0.03, depth=0.06):
    """moved (G, S, M, 3) against rest (G, R, 3) -> (G, S, F): distance quantiles 2 / 10 / 50 %, share within
    `near`, share behind a rest surface (normal side) within `depth`, mean penetration depth there (x 10)."""
    G, S, M, _ = moved.shape
    d = torch.cdist(moved.reshape(G, S * M, 3), rest)  # (G, S M, R)
    d = d + (~rest_valid).unsqueeze(1) * 1e3
    dmin, j = d.min(dim=-1)  # (G, S M)
    dmin, j = dmin.view(G, S, M), j.view(G, S, M)
    q = rest.gather(1, j.view(G, S * M, 1).expand(-1, -1, 3)).view(G, S, M, 3)
    n = rest_n.gather(1, j.view(G, S * M, 1).expand(-1, -1, 3)).view(G, S, M, 3)
    signed = ((moved - q) * n).sum(-1)  # (G, S, M)
    valid = part_valid.unsqueeze(1).expand(G, S, M)
    w = valid.float()
    count = w.sum(-1).clamp_min(1.0)  # (G, S)
    behind = (signed < 0) & (dmin < depth)
    big = (
        torch.where(valid, dmin, torch.full_like(dmin, 1e3)).sort(dim=-1).values
    )  # (G, S, M), invalid last
    n_valid = valid.sum(-1).clamp_min(1)  # (G, S)
    quant = [big.gather(-1, ((n_valid - 1).float() * f).long().unsqueeze(-1)).squeeze(-1).clamp_max(1.0) for f in (0.02, 0.1, 0.5)]  # fmt: skip
    return torch.stack(
        quant
        + [
            ((dmin < near) & valid).float().sum(-1) / count,
            (behind & valid).float().sum(-1) / count,
            10 * ((-signed).clamp(0, depth) * (behind & valid)).sum(-1) / count,
        ],
        dim=-1,
    )  # (G, S, F)


@torch.no_grad()
def contact_state(part, part_valid, rest, rest_n, rest_valid, xi, band=0.03):
    """Everything `contact_at` needs, computed once per cloud: rest points within `band` of the part at u = 0
    dropped, the part centroid, the screws xi (G, 6) (origin-reduced, detached) and g(0) (G, 1, F)."""
    part, rest, rest_n, xi = (
        part.float(),
        rest.float(),
        rest_n.float(),
        xi.detach().float(),
    )
    w = part_valid.float().unsqueeze(-1)  # (G, M, 1)
    centroid = (part * w).sum(1) / w.sum(1).clamp_min(1.0)  # (G, 3)
    d0 = torch.cdist(rest, part) + (~part_valid).unsqueeze(1) * 1e3  # (G, R, M)
    rest_valid = rest_valid & (d0.min(dim=-1).values > band)
    g0 = _features(part.unsqueeze(1), part_valid, rest, rest_n, rest_valid)  # (G, 1, F)
    return {"part": part, "part_valid": part_valid, "rest": rest, "rest_n": rest_n, "rest_valid": rest_valid, "xi": xi, "centroid": centroid, "g0": g0}  # fmt: skip


@torch.no_grad()
def contact_at(state, u, chunk=8):
    """g(u) - g(0) at offsets u (G, S) -> (G, S, F); the S offsets run in chunks to bound the (G, chunk M, R)
    distance matrix."""
    s, u = state, u.float()
    out = [
        _features(
            screw_motion(s["part"], s["xi"], s["centroid"], u[:, i : i + chunk]),
            s["part_valid"],
            s["rest"],
            s["rest_n"],
            s["rest_valid"],
        )
        for i in range(0, u.shape[1], chunk)  # bounded memory, not a batch loop
    ]
    return torch.cat(out, dim=1) - s["g0"]  # (G, S, F)

"""Barrier-root joint bounds: the admissible interval of each part's latent along the transport.

Screws are origin-reduced ``[omega | v]`` in the normalized object frame; labels are compact ``0..P-1``.
"""

import numpy as np
import torch

from src.contact import contact_at, contact_state, label_groups
from src.joints import JOINT_FIXED, JOINT_PRISMATIC, JOINT_REVOLUTE
from src.screw import fit_screw, point_reductions


def _part_means(values, labels):
    """Per-label means of values (N, D) -> (sorted unique labels (J,), means (J, D))."""
    part_ids = torch.unique(labels, sorted=True)
    means = [values[labels == part_id].mean(dim=0) for part_id in part_ids]
    return part_ids, torch.stack(means, dim=0)


@torch.no_grad()
def first_roots(
    barrier_head,
    transport,
    embeddings,
    twists,
    step=0.02,
    max_steps=100,
    anchor_window=0.1,
    extra=None,
):
    """The admissible interval of ``u -> barrier(transport(z0, xi, u))`` around 0, for P parts at once.
    ``extra(u)`` (P, S, 1) -> (P, S), when given, is added to the barrier (the contact term).

    embeddings (P, D); twists (P, 6) origin-reduced. One batched transport call over the grid
    u = step * (-max_steps..max_steps). The barrier is negative inside the limits, so the limits are the ends of a
    negative segment: the one holding the barrier's minimum over |u| <= anchor_window when that minimum is
    negative, else the nearest negative segment (a joint whose limits exclude the observed pose). The window, not
    the sign at u = 0, picks the segment: at rest most joints sit ON the lower limit, where a fitted barrier is ~0
    and its sign a coin flip. Each end is refined by linear interpolation. Returns (lower (P,), upper (P,),
    found_lower (P,) bool, found_upper (P,) bool) in flow units; an end that runs off the grid keeps the grid
    edge with found=False, a part with no negative value anywhere gets (0, 0), both unfound.
    """
    P, device, dtype = embeddings.shape[0], embeddings.device, embeddings.dtype
    grid = (
        torch.arange(-max_steps, max_steps + 1, device=device, dtype=dtype) * step
    )  # (S,)
    S = grid.shape[0]
    z0 = embeddings.unsqueeze(1).expand(P, S, -1)
    xi = twists.to(dtype).unsqueeze(1).expand(P, S, -1)
    u = grid.view(1, S, 1).expand(P, S, 1)
    values = barrier_head(transport(z0, xi, u)).squeeze(-1)  # (P, S)
    if extra is not None:
        values = values + extra(u)
    neg = values < 0
    idx = torch.arange(S, device=device)
    dist = (idx - max_steps).abs().unsqueeze(0).expand(P, S)

    nearest = torch.where(neg, dist, torch.full_like(dist, S)).argmin(dim=1)
    half = int(round(anchor_window / step))
    windowed = torch.where(dist <= half, values, torch.full_like(values, float("inf")))
    window_min = windowed.argmin(dim=1)
    window_neg = windowed.gather(1, window_min.unsqueeze(1)).squeeze(1) < 0
    anchor = torch.where(window_neg, window_min, nearest)  # (P,)
    any_neg = neg.any(dim=1)

    # segment ends: the last non-negative index before the anchor, the first after
    pos = ~neg
    before = torch.where(pos & (idx < anchor.unsqueeze(1)), idx, torch.full_like(dist, -1)).amax(dim=1)  # fmt: skip
    after = torch.where(pos & (idx > anchor.unsqueeze(1)), idx, torch.full_like(dist, S)).amin(dim=1)  # fmt: skip
    found_lower = any_neg & (before >= 0)
    found_upper = any_neg & (after < S)

    def interpolate(i_pos, i_neg):
        """Zero crossing between grid points i_pos (barrier >= 0) and i_neg (< 0); (P,) each."""
        v_pos = values.gather(1, i_pos.unsqueeze(1)).squeeze(1)
        v_neg = values.gather(1, i_neg.unsqueeze(1)).squeeze(1)
        denom = v_neg - v_pos
        alpha = torch.where(denom.abs() < 1e-12, torch.zeros_like(denom), -v_pos / denom)  # fmt: skip
        return grid[i_pos] + alpha.clamp(0.0, 1.0) * (grid[i_neg] - grid[i_pos])

    lower = interpolate(before.clamp(0, S - 1), (before + 1).clamp(0, S - 1))
    upper = interpolate(after.clamp(0, S - 1), (after - 1).clamp(0, S - 1))
    lower = torch.where(found_lower, lower, grid[0].expand(P))
    upper = torch.where(found_upper, upper, grid[-1].expand(P))
    lower = torch.where(any_neg, lower, torch.zeros_like(lower))
    upper = torch.where(any_neg, upper, torch.zeros_like(upper))
    return lower, upper, found_lower, found_upper


RANGE_STATS = ("mean", "median", "trimmed", "fit", "clean")


def _part_queries(
    embeddings, twists, labels, n_parts, stat, points=None, gt=None, keep=0.8
):
    """The per-part latent z (P, D) and twist xi (P, 6) the barrier is queried with.

    "mean" is the statistic the pooled barrier loss trains on (over the true parts); the others are inference-side
    robust variants: "median" coordinate-wise; "trimmed" the mean over the ``keep`` share of points nearest the
    part's median twist; "fit" the mean latent with the part's least-squares screw (needs points); "clean" the mean
    over the points of the part's dominant GT part (an oracle on segmentation errors, needs gt).
    """
    device, dtype = embeddings.device, embeddings.dtype
    labels_t = torch.as_tensor(labels, device=device, dtype=torch.long)  # (N,)
    twists_t = torch.as_tensor(twists, device=device, dtype=dtype)  # (N, 6)
    if stat == "mean":
        # summed on the CPU, in point order: index_add_ on CUDA sums with atomics in a run-dependent order
        lab_c = labels_t.cpu()
        z = (
            torch.zeros(n_parts, embeddings.shape[1], dtype=dtype)
            .index_add_(0, lab_c, embeddings.cpu())
            .to(device)
        )  # (P, D)
        xi = (
            torch.zeros(n_parts, 6, dtype=dtype)
            .index_add_(0, lab_c, twists_t.cpu())
            .to(device)
        )  # (P, 6)
        counts = torch.bincount(labels_t, minlength=n_parts).to(dtype).clamp_min(1.0).unsqueeze(-1)  # fmt: skip
        return z / counts, xi / counts
    z = torch.zeros(n_parts, embeddings.shape[1], device=device, dtype=dtype)
    xi = torch.zeros(n_parts, 6, device=device, dtype=dtype)
    if stat == "fit":
        omega_pts, moment_pts = point_reductions(np.asarray(torch.as_tensor(twists).float().cpu()), np.asarray(points))  # fmt: skip
    for part in range(
        n_parts
    ):  # P <= ~30 parts of uneven size: a loop, not a padded batch
        mask = labels_t == part
        if not mask.any():
            continue
        e, t = embeddings[mask].float(), twists_t[mask].float()  # (M, D), (M, 6)
        if stat == "median":
            z[part], xi[part] = e.median(dim=0).values, t.median(dim=0).values
        elif stat == "trimmed":
            dist = (t - t.median(dim=0).values).norm(dim=-1)  # (M,)
            near = dist <= dist.quantile(keep)
            z[part], xi[part] = e[near].mean(dim=0), t[near].mean(dim=0)
        elif stat == "fit":
            m = mask.cpu().numpy()
            z[part] = e.mean(dim=0)
            xi[part] = torch.as_tensor(fit_screw(np.asarray(points)[m], omega_pts[m], moment_pts[m]), device=device, dtype=dtype)  # fmt: skip
        elif stat == "clean":
            g = torch.as_tensor(gt, device=device)[mask]  # (M,)
            dom = g == g.mode().values
            z[part], xi[part] = e[dom].mean(dim=0), t[dom].mean(dim=0)
        else:
            raise ValueError(f"unknown range stat {stat!r}; one of {RANGE_STATS}")
    return z, xi


@torch.no_grad()
def part_roots(
    barrier_head,
    transport,
    embeddings,
    twists,
    labels,
    n_parts,
    step=0.02,
    max_steps=100,
    stat="mean",
    points=None,
    gt=None,
    geo_head=None,
    normals=None,
):
    """Barrier roots of each part's latent (``_part_queries``, the mean by default), walked both ways
    (``first_roots``).

    embeddings (N, D) torch; twists (N, 6) origin-reduced (torch or numpy); labels (N,) compact 0..P-1;
    points (N, 3) for stat "fit", gt (N,) for stat "clean"; with ``geo_head`` (a checkpoint trained with
    loss.barrier_geometry), points and normals (N, 3) give the contact term of src/contact.py.
    Returns (roots (P, 2) float64 [lower, upper] in flow units, found (P, 2) bool [lower, upper]); an unfound end
    keeps the grid edge ("at least this far").
    """
    z, xi = _part_queries(embeddings, twists, labels, n_parts, stat, points, gt)
    extra = None
    if geo_head is not None:
        dev = embeddings.device
        pts, nrm = (
            torch.as_tensor(points, device=dev).float(),
            torch.as_tensor(normals, device=dev).float(),
        )  # (N, 3)
        lab = torch.as_tensor(labels, device=dev, dtype=torch.long)  # (N,)
        state = contact_state(*label_groups(pts, nrm, lab, n_parts), xi)
        extra = lambda u: geo_head(torch.cat([contact_at(state, u[..., 0]), u.float()], dim=-1)).squeeze(-1)  # (P, S)  # fmt: skip
    lower, upper, found_lower, found_upper = first_roots(barrier_head, transport, z, xi, step, max_steps, extra=extra)  # fmt: skip
    roots = (
        torch.stack([lower, upper], dim=-1).cpu().numpy().astype(np.float64)
    )  # (P, 2)
    found = torch.stack([found_lower, found_upper], dim=-1).cpu().numpy()  # (P, 2)
    return roots, found


def roots_to_extents(roots, types, revolute_scale=np.pi):
    """Flow units (P, 2) -> the units ``articulate_predicted`` moves by under ``types`` (P,): radians on a
    hinge (``revolute_scale`` per flow unit), normalized length on a slide (one), 0 on a fixed part."""
    types = np.asarray(types)
    scale = np.where(types == JOINT_REVOLUTE, float(revolute_scale), 1.0)
    return roots * np.where(types == JOINT_FIXED, 0.0, scale)[:, None]


@torch.no_grad()
def part_limits_head(limit_head, embeddings, twists, labels, n_parts):
    """Predict per-part flow-unit limits `(roots (P, 2), found (P, 2))` via the limit head."""
    from src.model.model_utils import limits_from_head

    z, xi = _part_queries(embeddings, twists, labels, n_parts, "mean")  # (P, D), (P, 6)
    lo, hi = limits_from_head(limit_head, z.float(), xi.float())
    roots = torch.cat([lo, hi], dim=-1).double().cpu().numpy()  # (P, 2)
    return roots, np.ones_like(roots, dtype=bool)


def clamp_slide_roots(roots, types, points, labels, axis_dir):
    """Roots (P, 2) [lower, upper] in flow units with each slide's travel capped at the part's own extent along its
    axis (both ends scaled alike): a slide cannot leave its housing, so a drawer travels at most its depth and a
    button its length. points (N, 3), labels (N,) compact, axis_dir (P, 3); hinges and fixed parts unchanged."""
    out = np.asarray(roots, dtype=np.float64).copy()
    points = np.asarray(points, dtype=np.float64)
    for part in np.flatnonzero(
        np.asarray(types) == JOINT_PRISMATIC
    ):  # a few slides per object
        d = np.asarray(axis_dir[part], dtype=np.float64)
        mine = points[labels == part]
        width = out[part, 1] - out[part, 0]
        if not mine.size or not np.isfinite(width) or width <= 0:
            continue
        extent = float(np.ptp(mine @ (d / max(float(np.linalg.norm(d)), 1e-12))))
        if width > extent > 0:
            out[part] *= extent / width
    return out


@torch.no_grad()
def predicted_part_extents(
    barrier_head,
    transport,
    embeddings,
    twists,
    labels,
    types,
    revolute_scale=np.pi,
    step=0.02,
    max_steps=100,
):
    """Barrier roots per part, in the units ``articulate_predicted`` moves by.

    embeddings (N, D) torch; twists (N, 6) origin-reduced (torch or numpy); labels (N,) compact 0..P-1;
    types (P,) JOINT_* codes (``part_roots`` for the roots alone). Returns ``ranges`` (P, 2) float64 [lower, upper]:
    radians for revolute, normalized length for prismatic, 0 for fixed; ``roots`` (P, 2) in flow units;
    ``found_lower`` / ``found_upper`` (P,) bool.
    """
    roots, found = part_roots(barrier_head, transport, embeddings, twists, labels, len(types), step, max_steps)  # fmt: skip
    return {
        "ranges": roots_to_extents(roots, types, revolute_scale),
        "roots": roots,
        "found_lower": found[:, 0],
        "found_upper": found[:, 1],
    }


@torch.no_grad()
def infer_bounds(
    barrier_head,
    transport,
    embeddings,
    twists,
    labels,
    joint_types,
    norm_scale=1.0,
    revolute_scale=np.pi,
    step=0.02,
    max_steps=100,
):
    """Joint bounds as barrier roots along the latent transport, both ways from the part mean (``first_roots``).

    embeddings (N, D) torch; twists (N, 6) origin-reduced; labels (N,) any integer ids;
    joint_types (J,) over the sorted unique labels, from predict_part_joints
    (the benchmark's rule). FIXED parts get bounds 0. Roots scale
    by ``revolute_scale`` (revolute) or ``1 / norm_scale`` (prismatic).
    Returns dict of (J,) arrays over the sorted unique labels: ``part_ids``
    int64, ``joint_types`` int8, ``theta_lower`` / ``theta_upper`` float32
    (nan when no crossing), ``terminal_lower_score`` / ``terminal_upper_score`` (0 where a root was found, nan
    otherwise).
    """
    device = embeddings.device
    labels = torch.as_tensor(labels, device=device, dtype=torch.long)
    twists = torch.as_tensor(twists, device=device, dtype=embeddings.dtype)
    part_ids, part_embeddings = _part_means(embeddings, labels)
    _, part_twists = _part_means(twists, labels)

    joint_types = np.asarray(joint_types)
    norm_scale = float(np.asarray(norm_scale).reshape(()))
    part_scales = np.where(
        joint_types == JOINT_REVOLUTE, revolute_scale, 1.0 / norm_scale
    )
    lower, upper, found_lower, found_upper = first_roots(barrier_head, transport, part_embeddings, part_twists, step, max_steps)  # fmt: skip
    fixed = joint_types == JOINT_FIXED
    found_lower, found_upper = found_lower.cpu().numpy() | fixed, found_upper.cpu().numpy() | fixed  # fmt: skip
    lower = np.where(fixed, 0.0, np.where(found_lower, lower.cpu().numpy() * part_scales, np.nan))  # fmt: skip
    upper = np.where(fixed, 0.0, np.where(found_upper, upper.cpu().numpy() * part_scales, np.nan))  # fmt: skip
    return {
        "part_ids": part_ids.cpu().numpy().astype(np.int64),
        "joint_types": joint_types,
        "theta_lower": lower.astype(np.float32),
        "theta_upper": upper.astype(np.float32),
        "terminal_lower_score": np.where(found_lower, 0.0, np.nan).astype(np.float32),
        "terminal_upper_score": np.where(found_upper, 0.0, np.nan).astype(np.float32),
    }

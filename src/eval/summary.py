"""JSONL reader and per-dataset/per-stage summary aggregation for evaluation runs."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from src.eval.metrics import summarize_limits
from src.eval.tree import summarize_tree

__all__ = ["joint_block", "read_rows", "summarize"]


def read_rows(path: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Read `(stamp_or_none, rows)` from an evaluation JSONL file."""
    stamp, rows = None, []
    with open(path) as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if "stamp" in row:
                    stamp = row["stamp"]
                else:
                    row.setdefault("dataset", "")
                    if row.get("method") != "one_part_seen":
                        rows.append(row)
    return stamp, rows


def _pm(stats: dict[str, Any], key: str) -> str:
    return (
        f"{stats[key + '_mean']:.3f} +/- {stats[key + '_sd']:.3f}"
        if key + "_mean" in stats
        else "n/a"
    )


def joint_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool joint type confusion, axis angle medians, and sign-flip rate across rows."""
    blocks = [r["joints"] for r in rows if "joints" in r]
    confusion = np.sum([np.asarray(j["type_confusion"]) for j in blocks], axis=0)
    pairs = np.asarray(
        [p[:5] for j in blocks for p in j["pairs"]], dtype=np.float64
    ).reshape(-1, 5)
    rev = pairs[(pairs[:, 0] == 2) & (pairs[:, 1] == 2)]
    pri = pairs[(pairs[:, 0] == 1) & (pairs[:, 1] == 1)]
    scored = pairs[(pairs[:, 0] == pairs[:, 1]) & (pairs[:, 2] >= 0)]
    return {
        "matched_parts": int(confusion.sum()),
        "type_acc": float(confusion.trace() / max(confusion.sum(), 1)),
        "type_confusion": confusion.tolist(),
        "revolute_n": len(rev),
        "revolute_axis_deg_median": float(np.median(rev[:, 2]))
        if len(rev)
        else float("nan"),
        "revolute_axis_deg_p90": float(np.percentile(rev[:, 2], 90))
        if len(rev)
        else float("nan"),
        "revolute_line_median": float(np.median(rev[:, 3]))
        if len(rev)
        else float("nan"),
        "prismatic_n": len(pri),
        "prismatic_axis_deg_median": float(np.median(pri[:, 2]))
        if len(pri)
        else float("nan"),
        "sign_flip_rate": float((scored[:, 4] < 0).mean())
        if len(scored)
        else float("nan"),
    }


def _stats(rows: list[dict[str, Any]], has_art: bool) -> dict[str, Any]:
    """Aggregate per-stage means, standard deviations, K ratio, runtime, and joints."""
    stats: dict[str, Any] = {"n": len(rows)}
    extra = sorted(
        {
            k
            for r in rows
            for k in r
            if k.startswith(("giou_art_", "range_found_", "pt", "ma_"))
            and not isinstance(r[k], list)
        }
    )
    keys = ("giou", "miou", "pc") + (
        ("giou_art", "miou_art", "pc_art", "giou_artgt", "miou_artgt", *extra)
        if has_art
        else ()
    )
    for key in keys:
        vals = np.asarray([r[key] for r in rows if key in r], dtype=np.float64)
        if vals.size:
            stats[key + "_mean"] = float(vals.mean())
            stats[key + "_sd"] = float(vals.std(ddof=1) if vals.size > 1 else 0.0)
    for key in ("ae_t3", "le_t3", "ma_type", "ma_axis", "ma_axis_fold", "ma_pivot"):
        vals = np.asarray([x for r in rows for x in r.get(key, [])], dtype=np.float64)
        if vals.size:
            stats[key + "_mean"] = float(vals.mean())
            stats[key + "_median"] = float(np.median(vals))
            stats[key + "_n"] = int(vals.size)
    stats["k_ratio"] = float(np.mean([r["recovered_k"] / r["gt_k"] for r in rows]))
    stats["time_s"] = float(np.mean([r["time_s"] for r in rows]))
    if any("joints" in r for r in rows):
        stats["joints"] = joint_block(rows)
    return stats


def summarize(path: str) -> str:
    """Print per-dataset/per-stage summary tables and write `<path>.summary.json`."""
    stamp, rows = read_rows(path)
    k_label = (
        "GT (K = GT part count)"
        if not stamp or stamp["protocol"]["k"] == "metadata"
        else stamp["protocol"]["k"]
    )
    summary: dict[str, Any] = {"stamp": stamp, "K": k_label, "datasets": {}}
    extents = (
        stamp["protocol"].get("extents", "GT (oracle)") if stamp else "GT (oracle)"
    )
    print(
        f"\n{len(rows)} rows from {path}  [K = {summary['K']}; articulated extents: {extents}]"
    )
    for dataset in sorted({r["dataset"] for r in rows}):
        part_rows = [
            r for r in rows if r["dataset"] == dataset and r["method"] == "gt_parts"
        ]
        tree_rows = [
            r for r in rows if r["dataset"] == dataset and r["method"] == "gt_tree"
        ]
        d_rows = [
            r
            for r in rows
            if r["dataset"] == dataset and r["method"] not in ("gt_parts", "gt_tree")
        ]
        summary["datasets"][dataset] = {}
        if part_rows:
            lim = summarize_limits(part_rows)
            summary["datasets"][dataset]["gt_parts"] = lim
            print(
                f"{dataset}: limits on TRUE parts, flow units "
                "(mae ↓, corr ↑, const = family mean, best const = median)"
            )
            for family, s in lim.items():
                for side in ("hi", "lo"):
                    print(
                        f"  {family:<5} {side} n={s['n']:<4} hit {s[side + '_hit']:.3f}  "
                        f"mae {s.get(side + '_mae', float('nan')):.3f}  "
                        f"corr {s.get(side + '_corr', float('nan')):+.2f}  "
                        f"const {s[side + '_const_mae']:.3f}  "
                        f"best const {s[side + '_median_const_mae']:.3f}"
                    )
        if part_rows and "joints" in part_rows[0]:
            j = summary["datasets"][dataset]["gt_parts"]["joints"] = joint_block(
                part_rows
            )
            print(
                f"{dataset}: joints on TRUE parts: type acc {j['type_acc']:.3f}  "
                f"hinge axis deg median {j['revolute_axis_deg_median']:.1f}  "
                f"p90 {j['revolute_axis_deg_p90']:.1f}  (n={j['revolute_n']})"
            )
        if tree_rows:
            tr = summary["datasets"][dataset]["gt_tree"] = summarize_tree(tree_rows)
            print(
                f"{dataset}: kinematic tree of the TRUE parts, GT root given "
                f"({tr['objects']} objects, {tr['objects_deep']} with a part at depth >= 2)"
            )
            for key in ("default", "feat"):
                print(
                    f"  parent acc ({key:<7}) depth 1 {tr[f'parent_{key}_d1']:.3f} (n={tr['n_d1']})  "
                    f"depth >= 2 {tr[f'parent_{key}_deep']:.3f} (n={tr['n_deep']})  "
                    f"all {tr[f'parent_{key}_all']:.3f}"
                )
            print(
                f"  min-twist root acc {tr['root_acc']:.3f}  "
                f"feature / tree distance Spearman {tr['tree_corr_mean']:+.3f}"
            )
        if not d_rows:
            continue
        methods = sorted(
            {r["method"] for r in d_rows}, key=lambda m: (m.split("+")[0], m.count("+"))
        )
        width = max(11, max(len(m) for m in methods))
        has_art = any("giou_art" in r for r in d_rows)
        header = (
            f"{dataset or 'dataset':<{width}} {'n':>4} {'gIoU':>16} "
            f"{'mIoU':>16} {'PC':>16} {'K/GT_K':>7} {'time_s':>7}"
        )
        if has_art:
            header += f" {'gIoU_art':>16} {'mIoU_art':>16} {'gIoU_artgt':>11}"
        header += f" {'type_acc':>8} {'axis_deg':>8} {'line':>6} {'flips':>6}"
        print(header + "\n" + "-" * len(header))
        for method in methods:
            mine = [r for r in d_rows if r["method"] == method]
            s = _stats(mine, has_art)
            summary["datasets"][dataset][method] = s
            line = (
                f"{method:<{width}} {s['n']:>4} {_pm(s, 'giou'):>16} "
                f"{_pm(s, 'miou'):>16} {_pm(s, 'pc'):>16} "
                f"{s['k_ratio']:>7.2f} {s['time_s']:>7.2f}"
            )
            if has_art:
                line += (
                    f" {_pm(s, 'giou_art'):>16} {_pm(s, 'miou_art'):>16} "
                    f"{s.get('giou_artgt_mean', float('nan')):>11.3f}"
                )
            j = s.get("joints")
            if j:
                line += (
                    f" {j['type_acc']:>8.3f} {j['revolute_axis_deg_median']:>8.2f} "
                    f"{j['revolute_line_median']:>6.3f} {j['sign_flip_rate']:>6.1%}"
                )
            else:
                line += " " * 32
            print(line)

    out = path + ".summary.json"
    with open(out, "w") as handle:
        json.dump(summary, handle, indent=1)
    print(f"wrote {out}")
    return out

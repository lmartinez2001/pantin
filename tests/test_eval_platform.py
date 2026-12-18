"""src/eval: the metric registry on known cases, the readout pipeline (one record per stage), model
resolution, and the runner's queue / rows / summary on two CPU workers over a fake dataset."""

import json
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.eval import metrics as M
from src.eval import readouts as R
from src.eval.model import resolve_checkpoint
from src.eval.runner import read_rows, summarize


def two_boxes(n=400, seed=0):
    """Two cubes side by side: points (N, 3), gt (N,) and a perfect prediction."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(-0.5, 0.5, (n, 3)) + [-1.0, 0, 0]
    b = rng.uniform(-0.5, 0.5, (n, 3)) + [1.0, 0, 0]
    pts = np.concatenate([a, b]).astype(np.float32)
    gt = np.repeat([0, 1], n).astype(np.int64)
    return pts, gt


def record(pts, gt, labels, name="kmeans"):
    n = pts.shape[0]
    twists = np.zeros((n, 6), np.float32)
    twists[gt == 1, 2] = 1.0  # part 1 turns about z
    return M.Record(
        uid="u", dataset="d", index=0, name=name, points=pts, gt=gt, labels=labels, n_clusters=2,
        twists=twists, gt_twists=twists,
        gt_class=np.where(gt == 1, 2, 0).astype(np.int64), gt_theta_max=np.where(gt == 1, 0.5, 0.0),
        info={"spatial_iters": 2}, seconds=0.1, encode_s=0.01,
    )  # fmt: skip


def test_segmentation_metric_on_a_perfect_and_a_swapped_prediction():
    pts, gt = two_boxes()
    p = M.Protocol(articulated=False)
    perfect = M.METRICS["segmentation"](record(pts, gt, gt), p)
    assert perfect["giou"] == pytest.approx(1.0) and perfect["miou"] == pytest.approx(
        1.0
    )
    assert (
        perfect["pc"] == pytest.approx(0.0)
        and perfect["recovered_k"] == 2 == perfect["gt_k"]
    )
    one_part = M.METRICS["segmentation"](record(pts, gt, np.zeros_like(gt)), p)
    assert (
        one_part["recovered_k"] == 1 and one_part["giou"] < 0.5
    )  # an unmatched GT part costs -1


def test_joint_metric_reads_the_gt_screw_of_a_perfect_part():
    pts, gt = two_boxes()
    p = M.Protocol(articulated=True)
    row = M.METRICS["joints"](record(pts, gt, gt), p)["joints"]
    conf = np.asarray(row["type_confusion"])
    assert (
        conf.sum() == 2 and conf[0, 0] + conf[2, 2] >= 1
    )  # the fixed part is read as fixed
    for pair in row["pairs"]:
        if pair[0] == 2 and pair[1] == 2:
            assert pair[2] < 1e-3  # a part-constant screw gives the exact axis


def test_articulated_metric_with_gt_extents_and_timing_keys():
    pts, gt = two_boxes()
    p = M.Protocol(articulated=True)
    rec = record(pts, gt, gt)
    row = M.score(rec, p)
    assert row["cloud_seed"] == 42  # every row carries the seed of the cloud it scored
    assert row["extents"] == "GT" and {
        "giou_art",
        "miou_art",
        "pc_art",
        "giou_artgt",
    } <= set(row)
    assert row["giou_artgt"] == pytest.approx(
        1.0
    )  # GT joints on a perfect labelling reproduce the GT cloud
    assert (
        row["refine_spatial_iters"] == 2
        and row["time_s"] == 0.1
        and row["method"] == "kmeans"
    )
    assert "gt_art" in rec.cache  # computed once per object, shared by the stages


def test_axis_oracle_puts_a_part_typed_fixed_on_the_gt_hinge_line():
    """Zero predicted twists type every part fixed (no predicted line): the "axis" level then moves the
    GT-revolute part about the GT line, like "origin", not about a line through the frame origin."""
    pts, gt = two_boxes()
    rec = record(pts, gt, gt)
    rec.twists = np.zeros_like(rec.twists)
    gt_twists = rec.gt_twists.copy()
    gt_twists[gt == 1, 3:] = -np.cross(
        gt_twists[gt == 1, :3], [1.0, 0.0, 0.0]
    )  # hinge through (1, 0, 0)
    rec.gt_twists = gt_twists
    row = M.METRICS["articulated"](rec, M.Protocol(art_oracle="all"))
    assert row["giou_art_axis"] == row["giou_art_origin"] > row["giou_art_none"]
    assert "giou_art_range" not in row


def test_readout_yields_one_record_per_stage_with_the_jsonl_names():
    pts, gt = two_boxes()
    ro = R.parse_readouts(["kmeans"], ["mesh+spatial"])[0]
    assert ro.names == ["kmeans", "kmeans+mesh", "kmeans+mesh+spatial"]
    tri = np.array([[0, 1, 2]])
    ctx = {"points": pts, "features": np.concatenate([pts, np.zeros_like(pts)], 1), "twists": np.zeros((pts.shape[0], 6), np.float32),
           "n_clusters": 2, "gt": gt, "normals": None,
           "mesh_vertices": pts[:3], "mesh_faces": tri, "face_indices": np.zeros(pts.shape[0], np.int64)}  # fmt: skip
    out = list(R.run_readout(ro, ctx, seed=0))
    assert [o[0] for o in out] == ro.names
    for name, labels, info, seconds in out:
        assert labels.shape == gt.shape and seconds >= 0
    assert R.parse_readouts(["rigid"], [""])[0].names == ["rigid"]
    assert R.baseline_labels("naive_single", pts, 2, 0).max() == 0


def test_rigid_and_kmeans_share_one_kmeans_in_either_order_bit_identically():
    from src.inference import cluster_features_full

    pts, gt = two_boxes()
    rng = np.random.default_rng(1)
    feats = (rng.standard_normal((pts.shape[0], 8)) + 3 * gt[:, None]).astype(np.float32)  # fmt: skip
    twists = rng.standard_normal((pts.shape[0], 6)).astype(np.float32)
    base = {"points": pts, "features": feats, "twists": twists, "n_clusters": 2, "gt": gt}  # fmt: skip
    ref = {
        m: cluster_features_full(
            feats,
            n_clusters=2,
            normalize=True,
            method=m,
            random_state=3,
            points=pts,
            twists=twists,
        ).labels  # fmt: skip
        for m in ("kmeans", "rigid")
    }
    for order in (["kmeans", "rigid"], ["rigid", "kmeans"]):
        ctx = dict(base)
        for readout in R.parse_readouts(order, [""]):
            labels = list(R.run_readout(readout, ctx, seed=3))[0][1]
            assert np.array_equal(labels, ref[readout.method])
        assert "kmeans" in ctx


def test_model_resolution_prefers_the_newest_last_ckpt():
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            for d in ("261001-000000", "261002-000000"):
                os.makedirs(f"exp_results/arm/{d}")
                open(f"exp_results/arm/{d}/last.ckpt", "wb").close()
                open(f"exp_results/arm/{d}/best.ckpt", "wb").close()
            assert resolve_checkpoint("arm").endswith("261002-000000/last.ckpt")
            assert resolve_checkpoint("x/y.ckpt") == "x/y.ckpt"
            with pytest.raises(FileNotFoundError):
                resolve_checkpoint("nope")
        finally:
            os.chdir(cwd)


def test_summary_aggregates_per_dataset_and_stage(tmp_path):
    rows = []
    for ds in ("a", "b"):
        for uid in ("u1", "u2"):
            for m in ("kmeans", "kmeans+mesh"):
                rows.append({"uid": uid, "dataset": ds, "method": m, "giou": 0.5 if m == "kmeans" else 0.7, "miou": 0.6, "pc": 0.1,
                             "gt_k": 4, "recovered_k": 4, "time_s": 1.0, "giou_art": 0.2, "miou_art": 0.3, "pc_art": 0.4, "giou_artgt": 0.9, "miou_artgt": 0.9,
                             "joints": {"type_confusion": [[1, 0, 0], [0, 1, 0], [0, 0, 2]], "pairs": [[2, 2, 10.0, 0.05, 0.9], [1, 1, 5.0, -1.0, -0.8]]}})  # fmt: skip
    path = tmp_path / "e.jsonl"
    with open(path, "w") as f:
        f.write(
            json.dumps({"stamp": {"commit": "x", "protocol": {"k": "metadata"}}}) + "\n"
        )
        for r in rows:
            f.write(json.dumps(r) + "\n")
    out = summarize(str(path))
    s = json.load(open(out))
    assert s["K"].startswith("GT") and set(s["datasets"]) == {"a", "b"}
    assert s["datasets"]["a"]["kmeans+mesh"]["giou_mean"] == pytest.approx(0.7)
    j = s["datasets"]["a"]["kmeans"]["joints"]
    assert (
        j["type_acc"] == pytest.approx(1.0)
        and j["revolute_axis_deg_median"] == 10.0
        and j["sign_flip_rate"] == 0.5
    )
    stamp, back = read_rows(str(path))
    assert stamp["commit"] == "x" and len(back) == len(rows)


def test_runner_drains_the_queue_on_two_cpu_workers(monkeypatch, tmp_path):
    """Two forked workers over a fake 5-object dataset: a row for every (object, stage), the summary written."""
    import src.eval.datasets as D
    import src.eval.runner as runner
    import src.model.PVCNN.triplane_sample as enc
    from src.eval.readouts import parse_readouts

    class FakeModel:
        use_moment_twist = False
        feature_head = None
        cfg = SimpleNamespace(
            loss=SimpleNamespace(use_pose_code=False), pose_code_dim=0
        )

        def encode_planes(self, pc, normals):
            return pc  # (1, N, 3) stands in for the planes

        def twist_head(self, feats):
            return torch.zeros(*feats.shape[:-1], 6)

    class FakeDataset:
        def __len__(self):
            return 5

        def __getitem__(self, i):
            pts, gt = two_boxes(300, seed=i)
            n = pts.shape[0]
            return {"uid": f"obj{i}", "pc": torch.from_numpy(pts), "normals": torch.zeros(n, 3), "part_id": torch.from_numpy(gt),
                    "twists": torch.zeros(n, 6), "joint_class": torch.from_numpy(np.where(gt == 1, 2, 0)), "theta_max": torch.zeros(n),
                    "mesh_vertices": torch.from_numpy(pts[:3]), "mesh_faces": torch.tensor([[0, 1, 2]]), "point_face_index": torch.zeros(n, dtype=torch.long),
                    "link_names": ["base", "door"], "parent_link": ["", "base"], "link_part_ids": [0, 1], "root_link": "base",
                    "kinematic_distance": torch.tensor([[0.0, 1.0], [1.0, 0.0]])}  # fmt: skip

    fake_cfg = SimpleNamespace(copy=lambda: fake_cfg, dataset=None)
    monkeypatch.setattr(
        runner,
        "load_model",
        lambda ckpt, config, group, device: (FakeModel(), fake_cfg),
    )
    monkeypatch.setattr(runner, "compose_cfg", lambda group, config=None: fake_cfg)
    monkeypatch.setattr(runner, "checkpoint_identity", lambda p: {"path": p})
    monkeypatch.setattr(D, "build", lambda ds, cfg: FakeDataset())
    monkeypatch.setattr(
        enc,
        "sample_triplane_feat",
        lambda planes, pc: torch.cat([planes, torch.zeros_like(planes)], -1),
    )
    out = str(tmp_path / "rows.jsonl")
    runner.evaluate("fake.ckpt", ["fake"], parse_readouts(["kmeans"], ["spatial"]), M.Protocol(articulated=False, chamfer_points=64),
                    out, gpus=[-1], workers_per_gpu=2, threads=1, mp_context="fork")  # fmt: skip
    stamp, rows = read_rows(out)
    assert len(rows) == 5 * 3  # 5 objects x (kmeans, kmeans+spatial, gt_tree)
    assert {r["method"] for r in rows} == {"kmeans", "kmeans+spatial", "gt_tree"} and {
        r["index"] for r in rows
    } == set(range(5))
    assert os.path.exists(out + ".summary.json") and stamp["workers_per_gpu"] == 2
    tree = [r for r in rows if r["method"] == "gt_tree"]
    assert all(
        r["parent_feat"] == [-1, 0] and r["gt_parent"] == [-1, 0] for r in tree
    )  # two parts: the door hangs off the base


def _tiny_checkpoint(path, drop_loss_key=None, drop_state_key=None):
    """A tiny model's checkpoint in Lightning's layout, its saved cfg optionally missing a loss key."""
    from omegaconf import OmegaConf

    from tests.test_model_cpu import build

    model = build()
    saved = OmegaConf.to_container(model.cfg, resolve=True)
    if drop_loss_key:
        del saved["loss"][drop_loss_key]
    state = model.state_dict()
    if drop_state_key:
        del state[drop_state_key]
    torch.save({"hyper_parameters": {"cfg": saved}, "state_dict": state}, path)


def test_load_model_turns_the_pose_code_off_for_a_cfg_that_predates_it(tmp_path):
    from src.eval.model import load_model

    _tiny_checkpoint(tmp_path / "new.ckpt")
    _tiny_checkpoint(tmp_path / "old.ckpt", drop_loss_key="use_pose_code")
    _, cfg = load_model(
        str(tmp_path / "new.ckpt"), "configs/config.yaml", "tiny", "cpu"
    )
    assert cfg.loss.use_pose_code  # today's default, saved explicitly
    _, cfg = load_model(
        str(tmp_path / "old.ckpt"), "configs/config.yaml", "tiny", "cpu"
    )
    assert not cfg.loss.use_pose_code


def test_benchmark_clouds_take_the_fixed_seed_whatever_the_checkpoint(monkeypatch):
    import src.data.loaders.factory as factory
    import src.eval.datasets as D

    monkeypatch.setattr(factory, "build_dataset", lambda cfg, is_train: cfg.seed)
    cfg = SimpleNamespace(seed=43, dataset=SimpleNamespace())
    assert D.build(D.spec("partnet_test"), cfg) == D.CLOUD_SEED == 42
    assert M.Protocol().describe()["cloud_seed"] == 42


def test_load_model_raises_on_a_parameter_the_checkpoint_lacks(tmp_path):
    from src.eval.model import load_model

    _tiny_checkpoint(tmp_path / "x.ckpt", drop_state_key="twist_head.0.bias")
    with pytest.raises(RuntimeError, match="twist_head.0.bias"):
        load_model(str(tmp_path / "x.ckpt"), "configs/config.yaml", "tiny", "cpu")


def test_encode_splits_the_pose_code_and_hands_out_origin_twists(tmp_path):
    """The one encoder: identity channels apart from the pose code, no autograd graph, a moment head
    converted to origin form; infer's per-sample form is the same numbers."""
    from src.eval.model import encode_sample
    from src.eval.model import encode, load_model
    from src.screw import origin_from_moment

    _tiny_checkpoint(tmp_path / "m.ckpt")
    model, cfg = load_model(str(tmp_path / "m.ckpt"), "configs/config.yaml", "tiny", "cpu")  # fmt: skip
    g = torch.Generator().manual_seed(0)
    pc = torch.rand(1, 512, 3, generator=g) * 1.8 - 0.9  # (1, N, 3)
    normals = torch.nn.functional.normalize(torch.randn(1, 512, 3, generator=g), dim=-1)  # fmt: skip
    out = encode(model, pc, normals)
    assert out["pose_code"].shape == (1, 512, cfg.pose_code_dim)
    assert not out["twists"].requires_grad and not out["point_features"].requires_grad
    one = encode_sample(model, pc[0], normals[0])
    assert torch.equal(one["point_features"], out["point_features"][0])
    model.use_moment_twist = True
    moved = encode(model, pc, normals)["twists"]
    assert torch.equal(moved, origin_from_moment(out["twists"], pc))


def barrier_record(pts, gt):
    """The two-box record with a range module whose roots are the GT limits exactly: each point's embedding
    carries its part's (lo, hi) in flow units, B = (u - lo)(u - hi) along the transport [z0 | u]; the roots
    are computed on the GT parts the way the runner does (part_roots on the dense labels)."""
    from src.inference import part_roots
    from tests.test_range_stage import Quadratic, Shift

    rec = record(pts, gt, gt)
    scale = np.where(gt == 1, np.pi, 1.0)
    hi = rec.gt_theta_max / scale
    embeddings = torch.tensor(
        np.stack([np.zeros_like(hi), hi], -1), dtype=torch.float32
    )  # (N, 2)
    rec.roots = part_roots(
        Quadratic(), Shift(), embeddings, np.zeros((gt.size, 6)), gt, 2
    )
    rec.gt_theta_min, rec.gt_theta, rec.gt_joint_scale = np.zeros(gt.size), np.zeros(gt.size), scale  # fmt: skip
    return rec


def test_barrier_extents_reproduce_the_gt_score_when_the_roots_are_exact():
    pts, gt = two_boxes()
    oracle = M.score(record(pts, gt, gt), M.Protocol(articulated=True))
    honest = M.score(barrier_record(pts, gt), M.Protocol(articulated=True, art_ranges="barrier"))  # fmt: skip
    assert honest["extents"] == "barrier" and honest["range_found_upper"] == 1.0
    assert honest["giou_art"] == pytest.approx(oracle["giou_art"], abs=1e-3)
    hinge = [q for q in honest["joints"]["pairs"] if q[0] == 2][0]
    assert hinge[5] == pytest.approx(
        hinge[6], abs=2e-3
    )  # pred_ext next to gt_ext, radians


def test_true_part_limits_row_and_its_summary(tmp_path):
    pts, gt = two_boxes()
    row = M.limits(barrier_record(pts, gt), M.Protocol(art_ranges="barrier"))
    ((family, gt_lo, gt_hi, lo, hi, found_lo, found_hi),) = row[
        "limits"
    ]  # the fixed box has no row
    assert (
        family == "rev" and found_hi and gt_hi == pytest.approx(0.5 / np.pi, abs=1e-5)
    )
    assert hi == pytest.approx(gt_hi, abs=1e-3)
    parts = [["rev", 0.0, h, 0.0, h + e, True, True] for h, e in ((0.2, 0.01), (0.5, -0.02), (0.6, 0.0), (0.9, 0.03))]  # fmt: skip
    s = M.summarize_limits([{"limits": parts}])["rev"]
    assert s["n"] == 4 and s["hi_hit"] == 1.0 and s["hi_mae"] == pytest.approx(0.015)
    assert s["hi_corr"] > 0.99 and s["hi_const_mae"] == pytest.approx(0.2)
    assert s["hi_median_const_mae"] == pytest.approx(0.2)
    path = tmp_path / "l.jsonl"
    with open(path, "w") as f:
        f.write(json.dumps({"stamp": {"protocol": {"k": "metadata", "extents": "barrier roots"}}}) + "\n")  # fmt: skip
        f.write(json.dumps({"uid": "u", "dataset": "a", "method": "gt_parts", "index": 0, "limits": parts}) + "\n")  # fmt: skip
    assert json.load(open(summarize(str(path))))["datasets"]["a"]["gt_parts"]["rev"]["n"] == 4  # fmt: skip


def test_tree_row_recovers_a_depth_two_parent_from_tree_ordered_features():
    """A base -> arm -> hand chain whose features step along the chain: the feature MST hangs the hand on the arm
    (depth 2), and a feature space that puts the hand nearest the base makes it a child of the root."""
    from src.eval.tree import summarize_tree, tree_row

    rng = np.random.default_rng(0)
    gt = np.repeat([0, 1, 2], 100)  # (N,)
    points = rng.normal(size=(300, 3)).astype(
        np.float32
    )  # geometry carries no tree here
    topo = {"link_names": ["base", "arm", "hand"], "parent_link": ["", "base", "arm"], "link_part_ids": [0, 1, 2],
            "root_link": "base", "kinematic_distance": np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]])}  # fmt: skip
    chain = np.array([[1.0, 0.0], [0.7, 0.7], [0.0, 1.0]])[
        gt
    ]  # (N, 2), cosine distance grows with tree distance
    row = tree_row(points, chain, np.zeros((300, 6)), gt, topo)
    assert (
        row["depth"] == [0, 1, 2]
        and row["gt_parent"] == [-1, 0, 1]
        and row["parent_feat"] == [-1, 0, 1]
    )
    assert row["tree_corr"] > 0.8
    flat = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])[
        gt
    ]  # the hand nearest the base
    bad = tree_row(points, flat, np.zeros((300, 6)), gt, topo)
    assert bad["parent_feat"][2] != 1
    s = summarize_tree([row, bad])
    assert s["n_deep"] == 2 and s["parent_feat_deep"] == 0.5 and s["objects_deep"] == 2

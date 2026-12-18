"""Readouts: a base clusterer followed by refinement stages, with the labels after EVERY stage.

A readout "kmeans+mesh+spatial" yields three records: `kmeans`, `kmeans+mesh`, `kmeans+mesh+spatial`, so the
metrics report the whole refinement staircase. Base methods are the registered clusterers of
src.inference.clustering plus three controls (BASELINES); stages are the Stage entries of STAGES, each naming what
the runner hands its function (labels, points, **kwargs) -> (labels, info). Adding a stage = one entry in STAGES.
"""

import time
from dataclasses import dataclass

import numpy as np

BASELINES = ("naive_single", "xyz_kmeans", "oracle_centroid")
DEFAULT_METHODS = ("kmeans", "rigid")
DEFAULT_STACKS = ("mesh+absorb+spatial+body",)
FINAL_READOUTS = ("kmeans+mesh+absorb+spatial+body", "kmeans+mesh+spatial")
# the stage-info keys kept in a row (as refine_<stage>_<key>)
INFO_KEYS = ("faces_voted", "moved_fraction", "fragments_dissolved", "iters", "superpoints_voted", "mean_purity", "n_labels_after", "mean_alpha", "n_boundary", "atoms_moved", "n_atoms")  # fmt: skip
MESH = ("mesh_vertices", "mesh_faces", "face_indices")


@dataclass(frozen=True)
class Stage:
    """A refinement stage fn(labels, points, **kwargs) -> (labels, info) and what the runner hands it from the
    object's context: the ctx keys in `context`, the kNN edges at the k named by `knn` (as `edges`), the seed
    (as `random_state`) under `seeded`, the mesh's face components under `components` (strict mesh vote)."""

    fn: callable
    context: tuple = ()
    knn: str = ""
    seeded: bool = False
    components: bool = False


def _stages():
    from src.inference.clustering.atom_graph import atom_graph_refine
    from src.inference.clustering.field_reliability import atom_cluster_refine, field_reliability_refine, mesh_region_relabel  # fmt: skip
    from src.inference.clustering.mesh_refine import mesh_vote_refine
    from src.inference.clustering.static_absorb import static_absorb_refine
    from src.inference.clustering.refine import (
        largest_body_refine,
        spatial_coherence_refine,
        superpoint_vote_refine,
    )

    return {
        "spatial": Stage(spatial_coherence_refine, knn="k"),
        "body": Stage(largest_body_refine, ("twists",), knn="k"),
        "superpoint": Stage(superpoint_vote_refine, ("normals",), seeded=True),
        "mesh": Stage(mesh_vote_refine, MESH, components=True),
        "absorb": Stage(
            static_absorb_refine, ("twists", "features", *MESH), components=True
        ),
        "fieldvar": Stage(field_reliability_refine, ("twists",)),
        "region": Stage(mesh_region_relabel, ("twists", *MESH)),
        "atoms": Stage(atom_cluster_refine, ("twists", "features", *MESH)),
        "graph": Stage(atom_graph_refine, ("twists", "features", *MESH)),
    }


STAGES = None  # filled on first use (the refiners import torch-free numpy code, kept lazy for the CLI)


def stage_params(name):
    """(stage, {param: float}) of a stage name with parameters, e.g. "absorb@delta=0.1" (one readout per value)."""
    base, _, spec = name.partition("@")
    return base, {
        k: float(v) for k, v in (kv.split("=") for kv in spec.split(":") if kv)
    }


def stage(name) -> Stage:
    global STAGES
    if STAGES is None:
        STAGES = _stages()
    name = stage_params(name)[0]
    if name not in STAGES:
        raise ValueError(f"unknown readout stage {name!r}: one of {sorted(STAGES)}")
    return STAGES[name]


@dataclass(frozen=True)
class Readout:
    method: str  # base clusterer or baseline
    stages: tuple  # refinement stage names, applied in order

    @property
    def names(self):
        """The row name after the base method and after each stage: kmeans, kmeans+mesh, ..."""
        return [
            "+".join((self.method, *self.stages[:i]))
            for i in range(len(self.stages) + 1)
        ]


def final_readout(methods) -> str:
    """The row to quote among the method names of a results file: the first of FINAL_READOUTS present."""
    methods = set(methods)
    return next((m for m in FINAL_READOUTS if m in methods), FINAL_READOUTS[-1])


def parse_readouts(methods, stacks) -> list:
    """Every method under every stack; "" or "none" is the bare clusterer. An unknown method or stage raises
    here, before any model is loaded."""
    from src.inference import available_methods

    known = set(available_methods()) | set(BASELINES)
    out = []
    for m in methods:
        if m.partition("@")[0] not in known:  # name@parameters (the K-free readouts)
            raise ValueError(f"unknown readout method {m!r}: one of {sorted(known)}")
        for s in stacks:
            names = tuple(x for x in s.split("+") if x and x != "none")
            for x in names:
                stage(x)
            out.append(Readout(m, names))
    return out


def baseline_labels(name, points, n_clusters, seed, features=None, gt=None):
    """Labels (N,) of one control: one part, k-means on xyz, or the nearest GT feature centroid."""
    if name == "naive_single":
        return np.zeros(points.shape[0], dtype=np.int64)
    if name == "oracle_centroid":
        from src.inference.clustering.base import _l2_normalize

        f = _l2_normalize(np.asarray(features, dtype=np.float32))
        ids = np.unique(gt)
        cent = _l2_normalize(np.stack([f[gt == g].mean(axis=0) for g in ids]))
        return np.argmax(f @ cent.T, axis=1).astype(np.int64)
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(points).astype(np.int64)  # fmt: skip


KNN_KS = (
    10,
    12,
)  # rigid's and the spatial stage's k at their defaults: one query per object serves both


def _knn(ctx: dict, k: int):
    """The kNN edges of the object's cloud at k, built once per object (one query for the default ks)."""
    if ("knn", k) not in ctx:
        from src.inference.clustering.base import knn_graph, knn_graphs

        pts = np.asarray(ctx["points"], dtype=np.float32)
        graphs = knn_graphs(pts, KNN_KS) if k in KNN_KS else {k: knn_graph(pts, k)[0]}
        ctx.update({("knn", kk): e for kk, e in graphs.items()})
    return ctx[("knn", k)]


def _default_kmeans(ctx: dict, seed: int):
    """(labels (N,), seconds) of spherical k-means at its defaults, computed once per object (ctx) by whichever
    of the kmeans and rigid readouts runs first."""
    if "kmeans" not in ctx:
        from src.inference import cluster_features_full

        r = cluster_features_full(ctx["features"], n_clusters=ctx["n_clusters"], normalize=True, method="kmeans", random_state=seed)  # fmt: skip
        ctx["kmeans"] = (r.labels, float(r.info["time_s"]))
    return ctx["kmeans"]


def run_readout(
    readout: Readout, ctx: dict, seed: int, method_kwargs=None, stage_kwargs=None
):
    """Yield (name, labels (N,), info, seconds) after the base method and after each stage.

    ctx: points (N, 3), features (N, C), twists (N, 6) origin-reduced, n_clusters, gt (N,), normals (N, 3)
    or None, and the mesh (mesh_vertices, mesh_faces, face_indices) when the dataset returned one. ctx is
    per object: values the readouts share (the kmeans labels rigid starts from, the mesh's face components)
    are cached in it.
    """
    from src.inference import cluster_features_full

    t0 = time.perf_counter()
    if readout.method in BASELINES:
        labels = baseline_labels(readout.method, ctx["points"], ctx["n_clusters"], seed, ctx["features"], ctx["gt"])  # fmt: skip
        elapsed = time.perf_counter() - t0
    else:
        kwargs = dict((method_kwargs or {}).get(readout.method, {}))
        method, _, spec = readout.method.partition("@")
        if spec:
            kwargs["spec"] = spec
        if readout.method == "kmeans" and not {"n_init", "max_iter"} & set(kwargs):
            labels, elapsed = _default_kmeans(ctx, seed)
        else:
            # rigid's init is the default kmeans readout (same features, seed, restarts, iterations)
            reuse = readout.method == "rigid" and not {"n_init", "kmeans_max_iter"} & set(kwargs)  # fmt: skip
            if reuse:
                kwargs["kmeans_labels"], init_s = _default_kmeans(ctx, seed)
            if readout.method == "rigid" and "edges" not in kwargs:
                kwargs["edges"] = _knn(ctx, kwargs.get("knn", 10))
            result = cluster_features_full(
                ctx["features"],
                n_clusters=ctx["n_clusters"],
                normalize=True,
                method=method,
                random_state=seed,
                points=ctx["points"],
                twists=ctx["twists"],
                **kwargs,
            )
            labels, elapsed = result.labels, float(result.info["time_s"])
            if reuse:  # time_s keeps counting the init
                elapsed += init_s
    yield readout.names[0], labels, {}, elapsed

    info = {}
    for i, name in enumerate(readout.stages):
        st = stage(name)
        base, params = stage_params(name)
        kwargs = {**(stage_kwargs or {}).get(base, {}), **params}
        for k in st.context:
            kwargs.setdefault(k, ctx[k])
        if st.seeded:
            kwargs.setdefault("random_state", seed)
        t1 = time.perf_counter()
        if st.knn and "edges" not in kwargs:
            kwargs["edges"] = _knn(
                ctx, int(kwargs.get(st.knn, 12))
            )  # stage params parse as floats
        if st.components and kwargs.get("strict", True):
            # the mesh's components, computed once per object (by the first readout, which pays the time)
            if "face_components" not in ctx:
                from src.inference.clustering.mesh_refine import mesh_components

                ctx["face_components"] = mesh_components(ctx["mesh_faces"])
            kwargs.setdefault("face_components", ctx["face_components"])
        labels, stage_info = st.fn(labels, ctx["points"], **kwargs)
        elapsed += time.perf_counter() - t1
        info.update({f"{base}_{k}": v for k, v in stage_info.items() if k in INFO_KEYS})
        yield readout.names[i + 1], labels, dict(info), elapsed

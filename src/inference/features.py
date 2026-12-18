"""Twist layout constants and the feature PCA used for colouring and clustering.

A twist is (..., 6) laid out ``[angular | linear]``.
"""

from dataclasses import dataclass

import numpy as np
import torch


TWIST_ANGULAR = slice(0, 3)
TWIST_LINEAR = slice(3, 6)


def to_numpy(array):
    """Convert a tensor (detached, on CPU) or array-like to a NumPy array."""
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def l2_normalize(values: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """L2-normalize rows along the last axis with floor `eps`."""
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(norm, eps)


def split_twist(twists):
    """Split twists (..., 6) into ((..., 3) angular, (..., 3) linear) numpy arrays."""
    twists = to_numpy(twists)
    return twists[..., TWIST_ANGULAR], twists[..., TWIST_LINEAR]


@dataclass
class FeaturePCA:
    """A fitted PCA basis (mean + leading axes) that can be reapplied, e.g. to mesh vertices."""

    mean: np.ndarray  # (D,)
    components: np.ndarray  # (n_components, D)
    explained_variance_ratio: np.ndarray  # (n_components,)
    singular_values: np.ndarray | None = None  # (n_components,)
    n_samples: int = 0

    def transform(self, features, whiten=False):
        """Project features (..., D) onto the components -> (..., k) float32; whiten = unit variance per axis."""
        x = to_numpy(features).astype(np.float32, copy=False)
        proj = ((x - self.mean) @ self.components.T).astype(np.float32)
        if not whiten:
            return proj
        scale = self.singular_values / np.sqrt(self.n_samples - 1)
        return (proj / np.maximum(scale, 1e-8)).astype(np.float32)


def fit_feature_pca(features, n_components=3):
    """Fit a :class:`FeaturePCA` on features (N, D); n_components=None keeps the full spectrum.

    If D < n_components the component and ratio rows are zero-padded.
    """
    x = to_numpy(features).astype(np.float32, copy=False)
    mean = x.mean(axis=0)
    # Eigendecomposition of the (D, D) scatter matrix: the same axes and singular
    # values as the SVD of the centered rows at a fraction of the cost for N >> D.
    centered = (x - mean).astype(np.float64)
    evals, evecs = np.linalg.eigh(centered.T @ centered)
    order = np.argsort(evals)[::-1]
    singular_values = np.sqrt(np.clip(evals[order], 0.0, None))
    vt = evecs[:, order].T

    if n_components is None:
        n_components = vt.shape[0]
    k = min(n_components, vt.shape[0])
    components = vt[:k]
    kept_sv = np.asarray(singular_values[:k], dtype=np.float32)

    variances = singular_values.astype(np.float64) ** 2
    total = float(variances.sum())
    evr = np.zeros(n_components, dtype=np.float32)
    if total > 1e-12:
        evr[:k] = (variances[:k] / total).astype(np.float32)

    if components.shape[0] < n_components:
        pad = n_components - components.shape[0]
        components = np.pad(components, ((0, pad), (0, 0)))
        kept_sv = np.pad(kept_sv, (0, pad))
    return FeaturePCA(
        mean=mean.astype(np.float32),
        components=components.astype(np.float32),
        explained_variance_ratio=evr,
        singular_values=kept_sv,
        n_samples=int(x.shape[0]),
    )


def pca_projection_to_rgb(projection, value_range=None, return_range=False):
    """Per-channel min-max of a projection (N, C) to RGB in [0, 1].

    value_range=(lo, hi), each (1, C), normalizes against a reference range so
    a second set (mesh vertices) is coloured consistently; return_range=True
    also returns the (lo, hi) used.
    """
    proj = to_numpy(projection).astype(np.float32, copy=False)
    if value_range is None:
        lo = proj.min(axis=0, keepdims=True)
        hi = proj.max(axis=0, keepdims=True)
    else:
        lo, hi = value_range
        lo = np.asarray(lo, dtype=np.float32)
        hi = np.asarray(hi, dtype=np.float32)
    rgb = np.clip((proj - lo) / np.maximum(hi - lo, 1e-8), 0.0, 1.0).astype(np.float32)
    if return_range:
        return rgb, (lo, hi)
    return rgb


def project_pca_to_mesh(vertex_features, pca, value_range=None):
    """Colour mesh vertices (V, D) -> (V, 3) RGB with a PCA fitted on the point cloud."""
    return pca_projection_to_rgb(
        pca.transform(vertex_features), value_range=value_range
    )

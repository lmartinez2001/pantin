"""Shared joint codes, URDF joint vocabularies, and canonical geometry/readout constants."""

from __future__ import annotations

JOINT_FIXED: int = 0
JOINT_PRISMATIC: int = 1
JOINT_REVOLUTE: int = 2

# URDF joint types that actuate their child link.
ACTUATED: tuple[str, ...] = ("revolute", "prismatic", "continuous")

# A revolute joint wider than this in flow units (full turn = 2) is treated as continuous.
CONTINUOUS_WIDTH: float = 1.99

# Half-extent of the longest axis in the normalized object frame (total extent = 1.8).
NORMALIZE_PADDING: float = 0.9

# Canonical joint-readout thresholds shared by inference and evaluation.
FIXED_STRENGTH_FLOOR: float = 0.15
STATIC_TWIST_FLOOR: float = 0.2
ANGULAR_RATIO: float = 1.0 / 3.0

# Default benchmark point-cloud seed (overridable via EVAL_CLOUD_SEED).
DEFAULT_CLOUD_SEED: int = 42

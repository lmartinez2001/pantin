"""URDF dataset classes and multi-corpus dataset factory."""

from __future__ import annotations

from src.data.loaders.base import URDFDataset
from src.data.loaders.corpora import (
    ACDURDF,
    CORPORA,
    HOI4DURDF,
    ArticraftURDF,
    ArtiverseURDF,
    CorpusSpec,
    GRScenesURDF,
    LightwheelURDF,
    MultiScanURDF,
    PartnetMobilityURDF,
)
from src.data.loaders.factory import build_dataset

__all__ = [
    "ACDURDF",
    "CORPORA",
    "HOI4DURDF",
    "ArticraftURDF",
    "ArtiverseURDF",
    "CorpusSpec",
    "GRScenesURDF",
    "LightwheelURDF",
    "MultiScanURDF",
    "PartnetMobilityURDF",
    "URDFDataset",
    "build_dataset",
]

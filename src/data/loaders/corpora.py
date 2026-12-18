"""Declarative registry of articulated-object URDF corpora (replaces boilerplate subclasses)."""

from __future__ import annotations

from dataclasses import dataclass

from src.data.loaders.base import URDFDataset


@dataclass(frozen=True)
class CorpusSpec:
    """On-disk layout and registry metadata for one URDF corpus."""

    prefix: str  # split-list filename prefix (<prefix>_<role>.json)
    dataset_name: str  # dataset.data_type and configs/part_counts/<dataset_name>.json
    class_name: str
    data_path: str
    urdf_filename: str = "model.urdf"
    mesh_dir: str = "assets/meshes"


CORPUS_SPECS: tuple[CorpusSpec, ...] = (
    CorpusSpec("articraft", "articraft", "ArticraftURDF", "datasets/articraft/data"),
    CorpusSpec(
        "partnet",
        "partnet_mobility",
        "PartnetMobilityURDF",
        "datasets/partnet-mobility",
        urdf_filename="mobility.urdf",
        mesh_dir="textured_objs",
    ),
    CorpusSpec("grscenes", "grscenes", "GRScenesURDF", "datasets/grscenes"),
    CorpusSpec("acd", "acd", "ACDURDF", "datasets/acd"),
    CorpusSpec("lightwheel", "lightwheel", "LightwheelURDF", "datasets/lightwheel"),
    CorpusSpec("artiverse", "artiverse", "ArtiverseURDF", "datasets/artiverse"),
    CorpusSpec("hoi4d", "hoi4d", "HOI4DURDF", "datasets/hoi4d"),
    CorpusSpec("multiscan", "multiscan", "MultiScanURDF", "datasets/multiscan"),
)


def _make_loader_class(spec: CorpusSpec) -> type[URDFDataset]:
    return type(
        spec.class_name,
        (URDFDataset,),
        {
            "URDF_FILENAME": spec.urdf_filename,
            "MESH_DIR": spec.mesh_dir,
            "DATASET_NAME": spec.dataset_name,
            "__module__": __name__,
            "__doc__": f"URDFDataset for the `{spec.dataset_name}` corpus (`{spec.data_path}`).",
        },
    )


_CLASSES: dict[str, type[URDFDataset]] = {
    spec.class_name: _make_loader_class(spec) for spec in CORPUS_SPECS
}

ArticraftURDF = _CLASSES["ArticraftURDF"]
PartnetMobilityURDF = _CLASSES["PartnetMobilityURDF"]
GRScenesURDF = _CLASSES["GRScenesURDF"]
ACDURDF = _CLASSES["ACDURDF"]
LightwheelURDF = _CLASSES["LightwheelURDF"]
ArtiverseURDF = _CLASSES["ArtiverseURDF"]
HOI4DURDF = _CLASSES["HOI4DURDF"]
MultiScanURDF = _CLASSES["MultiScanURDF"]

# Split-list prefix -> (loader class, default corpus directory).
CORPORA: dict[str, tuple[type[URDFDataset], str]] = {
    spec.prefix: (_CLASSES[spec.class_name], spec.data_path) for spec in CORPUS_SPECS
}

__all__ = [
    "ACDURDF",
    "CORPORA",
    "CORPUS_SPECS",
    "HOI4DURDF",
    "ArticraftURDF",
    "ArtiverseURDF",
    "CorpusSpec",
    "GRScenesURDF",
    "LightwheelURDF",
    "MultiScanURDF",
    "PartnetMobilityURDF",
]

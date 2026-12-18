"""Batch the per-sample dicts of every URDFDataset."""

import torch
from torch.utils.data._utils.collate import default_collate

# per-sample tensors of variable size (the posed mesh), kept as lists like every non-tensor value (uid, topology)
RAGGED_KEYS = {"mesh_vertices", "mesh_faces", "point_face_index"}


def collate_samples(batch):
    """kinematic_distance (L_i, L_i) pads to (B, L_max, L_max) with -1 (the
    unconnected value, which consumers mask on); every other tensor stacks."""

    def collate_kinematic_distance():
        max_links = max(sample["kinematic_distance"].shape[0] for sample in batch)
        padded = []
        for sample in batch:
            distance = sample["kinematic_distance"]
            pad = distance.new_full((max_links, max_links), -1)
            pad[: distance.shape[0], : distance.shape[1]] = distance
            padded.append(pad)
        return torch.stack(padded, dim=0)

    def collate_value(key):
        if key == "kinematic_distance":
            return collate_kinematic_distance()
        if key in RAGGED_KEYS or not torch.is_tensor(batch[0][key]):
            return [sample[key] for sample in batch]
        return default_collate([sample[key] for sample in batch])

    return {key: collate_value(key) for key in batch[0]}

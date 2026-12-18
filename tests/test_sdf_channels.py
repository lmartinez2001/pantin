"""Dropping PartField's 64 SDF plane channels: state-dict stripping and cfg derivation."""

import unittest

import torch
from omegaconf import OmegaConf

from src.model.checkpoint import (
    SDF_CHANNELS,
    cfg_for_checkpoint,
    strip_sdf_channels,
)
from src.model.triplane import TriplaneTransformer


def _legacy_state(plane_channels=16, transformer_dim=4, hidden=7):
    """State dict in the pre-drop layout: outputs emit plane_channels + 64."""
    out = plane_channels + SDF_CHANNELS
    g = torch.Generator().manual_seed(0)
    return {
        "triplane_transformer.upsampler.weight": torch.randn(
            transformer_dim, out, 4, 4, generator=g
        ),
        "triplane_transformer.upsampler.bias": torch.randn(out, generator=g),
        "triplane_transformer.mlp.2.weight": torch.randn(out, hidden, generator=g),
        "triplane_transformer.mlp.2.bias": torch.randn(out, generator=g),
        "twist_head.0.weight": torch.randn(5, plane_channels, generator=g),
    }


class StripTest(unittest.TestCase):
    def test_strips_leading_channels_in_place(self):
        """The four output tensors lose their first 64 rows; the rest is untouched."""
        sd = _legacy_state()
        ref = {k: v.clone() for k, v in sd.items()}
        self.assertTrue(strip_sdf_channels(sd, plane_channels=16))
        self.assertEqual(
            sd["triplane_transformer.upsampler.weight"].shape, (4, 16, 4, 4)
        )
        self.assertEqual(sd["triplane_transformer.mlp.2.weight"].shape, (16, 7))
        self.assertEqual(sd["triplane_transformer.mlp.2.bias"].shape, (16,))
        torch.testing.assert_close(
            sd["triplane_transformer.upsampler.weight"],
            ref["triplane_transformer.upsampler.weight"][:, SDF_CHANNELS:],
        )
        torch.testing.assert_close(
            sd["triplane_transformer.mlp.2.weight"],
            ref["triplane_transformer.mlp.2.weight"][SDF_CHANNELS:],
        )
        torch.testing.assert_close(
            sd["twist_head.0.weight"], ref["twist_head.0.weight"]
        )

    def test_idempotent(self):
        """A state dict already in the new layout is left alone."""
        sd = _legacy_state()
        self.assertTrue(strip_sdf_channels(sd, plane_channels=16))
        before = {k: v.clone() for k, v in sd.items()}
        self.assertFalse(strip_sdf_channels(sd, plane_channels=16))
        for k in sd:
            torch.testing.assert_close(sd[k], before[k])

    def test_explicit_width_without_head(self):
        """PartField's checkpoint has no twist head; the model's width is passed in."""
        sd = _legacy_state()
        del sd["twist_head.0.weight"]
        self.assertTrue(strip_sdf_channels(sd, plane_channels=16))
        self.assertEqual(sd["triplane_transformer.upsampler.bias"].shape, (16,))

    def test_width_mismatch_is_ignored(self):
        """Only an exact +64 surplus is treated as the SDF block."""
        sd = _legacy_state()
        self.assertFalse(strip_sdf_channels(sd, plane_channels=10))
        self.assertEqual(sd["triplane_transformer.upsampler.bias"].shape, (80,))


class CfgTest(unittest.TestCase):
    def test_channels_come_from_the_twist_head(self):
        """A cfg saved at 512 is corrected to the head's input width."""
        cfg = OmegaConf.create({"triplane_channels_high": 512, "partfield_init": ""})
        cfg = cfg_for_checkpoint(cfg, _legacy_state())
        self.assertEqual(cfg.triplane_channels_high, 16)


class TransformerWidthTest(unittest.TestCase):
    def test_hidden_decoupled_from_output(self):
        """mlp hidden width can differ from triplane_dim; output is (N, 3, dim, H, W)."""
        net = TriplaneTransformer(
            input_dim=6,
            transformer_dim=8,
            transformer_layers=1,
            transformer_heads=2,
            triplane_low_res=2,
            triplane_high_res=8,
            triplane_dim=5,
            mlp_hidden=11,
        )
        self.assertEqual(net.mlp[0].out_features, 11)
        self.assertEqual(net.mlp[2].out_features, 5)
        out = net(torch.randn(2, 3, 6, 8, 8))
        self.assertEqual(out.shape, (2, 3, 5, 8, 8))


if __name__ == "__main__":
    unittest.main()

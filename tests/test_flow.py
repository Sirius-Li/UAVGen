"""Exercise actual Diffusers modules with tiny random weights. No external checkpoints."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxTransformer2DModel,
)

from uavgen.flow import (
    init_control,
    load_pair,
    sample,
    save_pair,
    training_loss,
    weighted_mse,
)
from uavgen.layout import LayoutEncoder


def tiny():
    vae = (
        AutoencoderKL(
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            block_out_channels=(8, 8, 8, 8),
            norm_num_groups=4,
            latent_channels=4,
            shift_factor=0.1,
            scaling_factor=0.35,
        )
        .eval()
        .requires_grad_(False)
    )
    transformer = (
        FluxTransformer2DModel(
            in_channels=16,
            num_layers=2,
            num_single_layers=1,
            attention_head_dim=16,
            num_attention_heads=2,
            joint_attention_dim=32,
            pooled_projection_dim=16,
            guidance_embeds=True,
            axes_dims_rope=(4, 6, 6),
        )
        .eval()
        .requires_grad_(False)
    )
    base = SimpleNamespace(
        vae=vae,
        transformer=transformer,
        scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True),
    )
    control = init_control(transformer, layers=1)
    layout = LayoutEncoder(
        embeds_in_dim=16,
        embeds_hidden_dim=16,
        embeds_out_dim=16,
        max_objs=3,
        img_resolution=32,
        latent_resolution=4,
        noise_latent_dim=4,
    )
    bank = {0: torch.rand(1, 16), 1: torch.rand(1, 16)}
    layout.set_cls_embs_bank(bank)
    batch = dict(
        pixels=torch.rand(1, 3, 32, 32),
        canvases=torch.rand(1, 3, 3, 32, 32),
        boxes=torch.tensor([[[2.0, 1, 12, 13], [14, 10, 6, 7], [0, 0, 0, 0]]]),
        classes=torch.tensor([[0, 1, 0]]),
        valid=torch.tensor([[1.0, 1.0, 0.0]]),
        weights=torch.ones(1, 4, 4),
    )
    text = (torch.rand(1, 6, 32), torch.rand(1, 16), torch.zeros(6, 3))
    return base, control, layout, bank, batch, text


class TestFlow(unittest.TestCase):
    def test_normalized_loss(self):
        result = weighted_mse(torch.tensor([1.0, 2.0]), torch.zeros(2), torch.tensor([1.0, 3.0]))
        self.assertAlmostEqual(result.item(), 3.25)

    def test_train_reload_and_sample(self):
        torch.manual_seed(21)
        base, control, layout, bank, batch, text = tiny()
        optimizer = torch.optim.AdamW(
            list(control.parameters()) + list(layout.parameters()), lr=1e-3
        )
        # The output projection and condition embedder both start at zero.
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(base, control, layout, batch, text)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            optimizer.step()
        self.assertGreater(layout.layout_img_fuse.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(layout.embeds_fuse.gate[0].weight.grad.abs().sum().item(), 0.0)
        self.assertTrue(all(p.grad is None for p in base.transformer.parameters()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example"
            save_pair(path, control, layout)
            control2, layout2 = load_pair(path)
            layout2.set_cls_embs_bank(bank)

            def generate(c, encoder):
                return sample(
                    base,
                    c.eval(),
                    encoder.eval(),
                    batch,
                    text,
                    steps=2,
                    generator=torch.Generator().manual_seed(17),
                )

            a, b = generate(control, layout), generate(control2, layout2)
            self.assertEqual(a.shape, (1, 3, 32, 32))
            self.assertTrue(torch.isfinite(a).all())
            torch.testing.assert_close(a, b)

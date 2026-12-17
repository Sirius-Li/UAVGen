# Copyright 2024 The HuggingFace Inc. team, Black Forest Labs and The InstantX Team.
# Licensed under the Apache License, Version 2.0. See third_party/DIFFUSERS-LICENSE.txt.
# Modified for UAVGen: share the visual layout condition across training and sampling.
"""The two FLUX branches share a noise level and token grid, but have different pooled text."""

import json

import numpy as np
import torch
from diffusers import FluxControlNetModel, FluxPipeline
from diffusers.pipelines.flux.pipeline_flux import calculate_shift

from .layout import LayoutEncoder


def pack(z):
    return FluxPipeline._pack_latents(z.contiguous(), *z.shape)


def init_control(transformer, layers=4):
    config = transformer.config
    control = FluxControlNetModel.from_transformer(
        transformer,
        attention_head_dim=config.attention_head_dim,
        num_attention_heads=config.num_attention_heads,
        num_layers=layers,
        num_single_layers=0,
    )
    last = control.transformer_blocks[-1]
    last.attn.to_add_out.requires_grad_(False)
    last.ff_context.requires_grad_(False)
    return control


def load_pair(root):
    return (
        FluxControlNetModel.from_pretrained(root / "flux_controlnet", local_files_only=True),
        LayoutEncoder.from_pretrained(root / "layout_encoder", local_files_only=True),
    )


def save_pair(root, control, layout):
    root.mkdir(exist_ok=False, parents=True)
    control.save_pretrained(root / "flux_controlnet", safe_serialization=True)
    # Diffusers 0.32.2 carries this transformer-only field into ControlNet exports.
    path = root / "flux_controlnet" / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if "out_channels" in config and config["out_channels"] is None:
        del config["out_channels"]
        path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    layout.save_pretrained(root / "layout_encoder", safe_serialization=True)


def condition(vae, layout, batch, generator=None):
    device, dtype = vae.device, vae.dtype
    latent, pooled = layout(
        clss=batch["classes"].to(device),
        bboxs=batch["boxes"].to(device, dtype),
        masks=batch["valid"].to(device, dtype),
        layout_pixel_values=batch["canvases"].to(device, dtype),
        vae=vae,
        resolution=batch["canvases"].shape[-1],
        generator=generator,
    )
    ids = FluxPipeline._prepare_latent_image_ids(
        latent.shape[0], latent.shape[2] // 2, latent.shape[3] // 2, device, dtype
    )
    return pack(latent), pooled, ids


def velocity(transformer, control, noisy, time, text, layout_cond, scale=1.0, guidance=3.5):
    tokens, global_text, text_ids = text
    image, local_text, image_ids = layout_cond
    g = noisy.new_full((len(noisy),), guidance)
    common = dict(
        hidden_states=noisy,
        timestep=time / 1000,
        encoder_hidden_states=tokens,
        txt_ids=text_ids,
        img_ids=image_ids,
        return_dict=False,
    )
    double, single = control(
        **common,
        controlnet_cond=image,
        pooled_projections=local_text,
        conditioning_scale=scale,
        guidance=g if transformer.config.guidance_embeds else None,
    )
    return transformer(
        **common,
        pooled_projections=global_text,
        controlnet_block_samples=double,
        controlnet_single_block_samples=single,
        guidance=g if transformer.config.guidance_embeds else None,
    )[0]


def weighted_mse(prediction, target, weight):
    """Match the normalized weighted mean used by torch 2.6, also on torch 2.5."""
    if prediction.shape != weight.shape or prediction.shape != target.shape:
        raise ValueError("Packed velocities and spatial weights must have the same shape")
    return (
        (prediction.float() - target.float()).square() * weight.float()
    ).sum() / weight.float().sum()


def training_loss(base, control, layout, batch, text):
    vae = base.vae
    with torch.no_grad():
        z = vae.encode(batch["pixels"].to(vae.device, vae.dtype)).latent_dist.sample()
        z = (z - vae.config.shift_factor) * vae.config.scaling_factor
        weights = pack(batch["weights"].to(vae.device)[:, None].expand_as(z))
        clean = pack(z)
    cond = condition(vae, layout, batch)
    noise = torch.randn_like(clean)
    # Logit-normal time sampling (mean 0, standard deviation 1).
    schedule = base.scheduler
    count = len(schedule.timesteps)
    indices = (torch.randn(len(clean)).sigmoid() * count).long().clamp_max(count - 1)
    ts = schedule.timesteps.cpu()[indices].to(vae.device)
    sigma = schedule.sigmas.cpu()[indices].to(clean).view(-1, 1, 1)
    noisy = (1 - sigma) * clean + sigma * noise
    pred = velocity(base.transformer, control, noisy, ts, text, cond)
    return weighted_mse(pred, noise - clean, weights)


@torch.no_grad()
def sample(base, control, layout, batch, text, steps=28, scale=0.6, guidance=3.5, generator=None):
    """Return decoded BCHW images in the VAE output range."""
    if steps < 1:
        raise ValueError("At least one denoising step is required")
    cond = condition(base.vae, layout, batch, generator)
    ref = cond[0]
    side = batch["canvases"].shape[-1]
    # Draw in BCHW order before FLUX's 2x2 packing.
    z = pack(
        torch.randn(
            len(ref),
            ref.shape[-1] // 4,
            side // 8,
            side // 8,
            device=ref.device,
            dtype=ref.dtype,
            generator=generator,
        )
    )
    scheduler = base.scheduler
    cfg = scheduler.config
    mu = calculate_shift(
        z.shape[1], cfg.base_image_seq_len, cfg.max_image_seq_len, cfg.base_shift, cfg.max_shift
    )
    scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), device=z.device, mu=mu)
    for t in scheduler.timesteps:
        v = velocity(
            base.transformer, control, z, t.expand(len(z)).to(z.dtype), text, cond, scale, guidance
        )
        z = scheduler.step(v, t, z, return_dict=False)[0].to(ref.dtype)
    latents = FluxPipeline._unpack_latents(z, side, side, 8)
    latents = latents / base.vae.config.scaling_factor + base.vae.config.shift_factor
    return base.vae.decode(latents, return_dict=False)[0]

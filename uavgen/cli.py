# Copyright 2024 The HuggingFace Inc. team, Black Forest Labs and The InstantX Team.
# Licensed under the Apache License, Version 2.0. See third_party/DIFFUSERS-LICENSE.txt.
# Modified for UAVGen: share the visual layout condition across training and sampling.
"""Single-device training and sampling with local FLUX.1-dev components."""

import argparse
from functools import lru_cache
from pathlib import Path

import torch
from accelerate.utils import set_seed
from diffusers import FluxPipeline
from torch.utils.data import DataLoader
from tqdm import tqdm

from .coco import save_image, write
from .data import LayoutData
from .flow import init_control, load_pair, sample, save_pair, training_loss
from .layout import LayoutEncoder


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for name in ("train", "generate"):
        cmd = sub.add_parser(name)
        for key in ("model", "annotations", "images", "prototypes", "output"):
            cmd.add_argument("--" + key, type=Path, required=True)
        cmd.add_argument("--seed", type=int, default=42)
        cmd.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
        cmd.add_argument(
            "--clean-prompt",
            action="store_true",
            help="Remove the repeated word in the archived scene prompt.",
        )
        if name == "generate":
            cmd.add_argument("--checkpoint", type=Path, required=True)
            cmd.add_argument("--steps", type=int, default=28)
            cmd.add_argument("--scale", type=float, default=0.6)
            cmd.add_argument("--guidance", type=float, default=3.5)
        else:
            cmd.add_argument("--steps", type=int, default=60000)
            cmd.add_argument("--accumulate", type=int, default=8)
            cmd.add_argument("--save-every", type=int, default=3000)
            cmd.add_argument("--lr", type=float, default=1e-5)
            cmd.add_argument("--foreground-weight", type=float, default=2.0)
            cmd.add_argument(
                "--joint-layout", action="store_true", help="Also update the layout encoder."
            )
            cmd.add_argument("--gradient-checkpointing", action="store_true")
    a = p.parse_args()
    if a.steps < 1 or (
        a.mode == "train"
        and (a.accumulate < 1 or a.save_every < 1 or a.lr <= 0 or a.foreground_weight < 0)
    ):
        p.error("Check the training or sampling parameters")
    for k in ("model", "images", "prototypes"):
        if not getattr(a, k).is_dir():
            p.error(f"--{k} must be a local directory")
    if a.output.exists():
        p.error("--output must be a new directory")
    return a


def freeze_base(base):
    for model in (base.vae, base.transformer, base.text_encoder, base.text_encoder_2):
        model.requires_grad_(False).eval()


def setup_text(base, data, layout):
    """CLIP provides class embeddings. The global prompt also uses T5."""
    with torch.no_grad():
        bank = base._get_clip_prompt_embeds(["An aerial image of " + name for name in data.names])
    layout.set_cls_embs_bank(dict(enumerate(bank.split(1))))

    @lru_cache(maxsize=32)
    @torch.no_grad()
    def encode(prompt):
        return base.encode_prompt(prompt=prompt, prompt_2=prompt)

    return encode


def batches(loader):
    while True:
        yield from loader


def train(args, base, data, device, dtype):
    control = (
        init_control(base.transformer, min(4, base.transformer.config.num_layers))
        .to(device=device, dtype=torch.float32)
        .train()
    )
    dim = base.transformer.config.pooled_projection_dim
    layout = LayoutEncoder(
        embeds_in_dim=dim,
        embeds_hidden_dim=dim,
        embeds_out_dim=dim,
        noise_latent_dim=base.vae.config.latent_channels,
    ).to(device)
    layout.train(args.joint_layout).requires_grad_(args.joint_layout)
    encode = setup_text(base, data, layout)
    if args.gradient_checkpointing:
        base.transformer.enable_gradient_checkpointing()
        control.enable_gradient_checkpointing()
    parameters = [p for m in (control, layout) for p in m.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    iterator = batches(DataLoader(data, batch_size=1, shuffle=True))
    bar = tqdm(range(1, args.steps + 1), desc="Optimizer steps")
    for step in bar:
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(args.accumulate):
            batch = next(iterator)
            text = encode(batch["prompt"][0])
            with torch.autocast(device.type, dtype=dtype, enabled=dtype == torch.bfloat16):
                loss = training_loss(base, control, layout, batch, text) / args.accumulate
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward()
            total += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        bar.set_postfix(loss=total)
        if step % args.save_every == 0 and step < args.steps:
            save_pair(args.output / f"checkpoint-{step}", control, layout)
    save_pair(args.output / "final", control, layout)


@torch.no_grad()
def generate(args, base, data, device, dtype):
    control, layout = load_pair(args.checkpoint)
    control.to(device, dtype).eval()
    layout.to(device, dtype).eval()
    encode = setup_text(base, data, layout)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    for batch in tqdm(DataLoader(data, batch_size=1, shuffle=False), desc="Layouts"):
        text = encode(batch["prompt"][0])
        pixels = sample(
            base,
            control,
            layout,
            batch,
            text,
            steps=args.steps,
            scale=args.scale,
            guidance=args.guidance,
            generator=generator,
        )
        image = base.image_processor.postprocess(pixels, output_type="pil")[0]
        image = image.resize((int(batch["width"][0]), int(batch["height"][0])))
        save_image(image, args.output / "images", batch["name"][0])


def main():
    args = arguments()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.precision == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Use a BF16-capable GPU or --precision fp32 with sufficient memory")
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    data = LayoutData(
        args.annotations,
        args.images,
        args.prototypes,
        clean_prompt=args.clean_prompt,
        foreground_weight=getattr(args, "foreground_weight", 2.0),
        seed=args.seed,
    )
    base = FluxPipeline.from_pretrained(args.model, torch_dtype=dtype, local_files_only=True).to(
        device
    )
    freeze_base(base)
    base.set_progress_bar_config(disable=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["classes"] = data.names
    write(args.output / "run.json", config)
    action = train if args.mode == "train" else generate
    action(args, base, data, device, dtype)


if __name__ == "__main__":
    main()

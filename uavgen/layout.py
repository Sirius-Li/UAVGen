# Derived from Diffusers embeddings (Apache 2.0). See third_party/README.md.
# UAVGen adds per-object RGB canvases, gated class fusion and a checkpoint-compatible layout head.
"""Visual prototype and text-layout conditioning, compatible with UAVGen layout weights."""

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.activations import FP32SiLU
from diffusers.models.modeling_utils import ModelMixin
from torch import nn


def get_fourier_embeds_from_boundingbox(embed_dim, box):
    """
    Args:
        embed_dim: int
        box: normalized xyxy bounding boxes with shape [B, N, 4]
    Returns:
        [B x N x (8 * embed_dim)] tensor of positional embeddings
    """
    batch_size, num_boxes = box.shape[:2]
    emb = 100 ** (torch.arange(embed_dim) / embed_dim)
    emb = emb[None, None, None].to(device=box.device, dtype=box.dtype)
    emb = emb * box.unsqueeze(-1)
    emb = torch.stack((emb.sin(), emb.cos()), dim=-1)
    emb = emb.permute(0, 1, 3, 4, 2).reshape(batch_size, num_boxes, embed_dim * 2 * 4)
    return emb


class PixArtAlphaTextProjection(nn.Module):
    """
    Project class features through a two-layer MLP.
    Adapted from https://github.com/PixArt-alpha/PixArt-alpha/blob/master/diffusion/model/nets/PixArt_blocks.py
    """

    def __init__(self, in_features, hidden_size, out_features=None, act_fn="gelu_tanh"):
        super().__init__()
        if out_features is None:
            out_features = hidden_size
        self.linear_1 = nn.Linear(in_features=in_features, out_features=hidden_size, bias=True)
        if act_fn == "gelu_tanh":
            self.act_1 = nn.GELU(approximate="tanh")
        elif act_fn == "silu":
            self.act_1 = nn.SiLU()
        elif act_fn == "silu_fp32":
            self.act_1 = FP32SiLU()
        else:
            raise ValueError(f"Unknown activation function: {act_fn}")
        self.linear_2 = nn.Linear(in_features=hidden_size, out_features=out_features, bias=True)

    def forward(self, caption):
        hidden_states = self.linear_1(caption)
        hidden_states = self.act_1(hidden_states)
        hidden_states = self.linear_2(hidden_states)
        return hidden_states


class GatedAttentionFusion(nn.Module):
    def __init__(self, dim):
        super(GatedAttentionFusion, self).__init__()
        self.dim = dim
        self.attention = nn.Sequential(
            nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1), nn.Sigmoid()
        )
        self.gate = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())

    def forward(self, x):
        attention_scores = self.attention(x)
        gate_values = self.gate(x)
        gated_features = x * gate_values
        fused_feature = torch.sum(gated_features * attention_scores, dim=1)
        return fused_feature


class LayoutEncoder(ModelMixin, ConfigMixin):
    ignore_for_config = [
        "cls_2_prompt_embeds",
        "text_mlp",
        "text_bbox_mlp",
        "null_positive_feature",
        "null_position_feature",
        "embeds_fuse",
        "layout_img_fuse",
        "null_img_feature",
    ]

    @register_to_config
    def __init__(
        self,
        embeds_in_dim=768,
        embeds_out_dim=768,
        embeds_hidden_dim=768,
        cls_2_prompt_embeds=None,
        max_objs=30,
        fourier_freqs=8,
        noise_latent_dim=16,
        img_resolution=512,
        latent_resolution=64,
    ):
        super().__init__()
        self.fourier_embedder_dim = fourier_freqs
        self.position_dim = fourier_freqs * 2 * 4
        self.embeds_in_dim = embeds_in_dim
        self.embeds_hidden_dim = embeds_hidden_dim
        if embeds_out_dim is None:
            embeds_out_dim = embeds_in_dim
        elif isinstance(embeds_out_dim, tuple):
            embeds_out_dim = embeds_out_dim[0]
        self.embeds_out_dim = embeds_out_dim
        self.noise_latent_dim = noise_latent_dim
        self.img_resolution = img_resolution
        self.latent_resolution = latent_resolution
        self.cls_2_prompt_embeds = cls_2_prompt_embeds
        self.text_mlp = PixArtAlphaTextProjection(
            in_features=self.embeds_in_dim,
            hidden_size=self.embeds_hidden_dim,
            out_features=self.embeds_hidden_dim,
            act_fn="silu",
        )
        self.text_bbox_mlp = PixArtAlphaTextProjection(
            in_features=self.embeds_hidden_dim + self.position_dim,
            hidden_size=self.embeds_out_dim // 2,
            out_features=self.embeds_out_dim,
            act_fn="silu",
        )
        self.null_positive_feature = nn.Parameter(torch.zeros([self.embeds_hidden_dim]))
        self.null_position_feature = nn.Parameter(torch.zeros([self.position_dim]))
        self.embeds_fuse = GatedAttentionFusion(embeds_out_dim)
        self.layout_img_fuse = nn.Conv3d(
            in_channels=max_objs, out_channels=1, kernel_size=1, stride=1, bias=True
        )
        self.null_img_feature = nn.Parameter(
            torch.zeros([3, self.img_resolution, self.img_resolution])
        )

    def set_cls_embs_bank(self, cls_embs_bank):
        self.cls_2_prompt_embeds = cls_embs_bank

    def forward(self, clss, bboxs, masks, layout_pixel_values, vae, resolution=512, generator=None):
        """Fuse N object canvases, then encode one RGB layout with the frozen VAE."""
        if resolution != self.img_resolution or clss.shape[1] != self.layout_img_fuse.in_channels:
            raise ValueError("Layout slots or resolution differ from the checkpoint")
        if self.cls_2_prompt_embeds is None:
            raise ValueError("Set the class embedding bank before encoding a layout")
        xy, wh = bboxs.chunk(2, dim=-1)
        boxes_xyxy = (torch.cat((xy, xy + wh), dim=-1) / resolution).clamp(0, 1)
        xyxy_embedding = get_fourier_embeds_from_boundingbox(self.fourier_embedder_dim, boxes_xyxy)
        keys = sorted(self.cls_2_prompt_embeds)
        if keys != list(range(len(keys))):
            raise ValueError("Use dense, zero-based internal class indices")
        bank = torch.cat([self.cls_2_prompt_embeds[i].reshape(1, -1) for i in keys]).to(bboxs)
        cls_emb = bank[clss.long()]
        masks_expanded = masks.unsqueeze(-1)
        xyxy_embedding = (
            xyxy_embedding * masks_expanded + (1 - masks_expanded) * self.null_position_feature
        )
        positive_embeddings = self.text_mlp(cls_emb)
        pos_null = self.null_positive_feature.view(1, 1, -1)
        positive_embeddings = positive_embeddings * masks_expanded + (1 - masks_expanded) * pos_null
        text_bbox_fused = torch.cat([positive_embeddings, xyxy_embedding], dim=-1)
        text_bbox_embeds = self.text_bbox_mlp(text_bbox_fused)
        fused_text_bbox_embeds = self.embeds_fuse(text_bbox_embeds)
        masks_expanded = masks[..., None, None, None]
        img_null = self.null_img_feature.view(
            1, 1, 3, self.img_resolution, self.img_resolution
        ).expand(*clss.shape, -1, -1, -1)
        layout_pixel_values = layout_pixel_values * masks_expanded + img_null * (1 - masks_expanded)
        layout_pixel_values = self.layout_img_fuse(layout_pixel_values)
        layout_pixel_values = layout_pixel_values.squeeze(dim=1)
        layout_latent = vae.encode(layout_pixel_values.to(dtype=vae.dtype)).latent_dist.sample(
            generator=generator
        )
        layout_latent = (layout_latent - vae.config.shift_factor) * vae.config.scaling_factor
        return layout_latent, fused_text_bbox_embeds

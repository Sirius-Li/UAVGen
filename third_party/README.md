# Third-party components

The training and sampling code in `uavgen/cli.py` and `uavgen/flow.py` adapts the [Diffusers FLUX training example](https://github.com/huggingface/diffusers/tree/v0.32.2/examples/controlnet) and [FLUX ControlNet pipeline](https://github.com/huggingface/diffusers/blob/v0.32.2/src/diffusers/pipelines/flux/pipeline_flux_controlnet.py) for visual prototypes and class-conditioned layouts. The projection and Fourier features in `uavgen/layout.py` follow the implementations in [Diffusers embeddings](https://github.com/huggingface/diffusers/blob/v0.32.2/src/diffusers/models/embeddings.py), including the PixArt and GLIGEN contributions.

- Copyright 2024 The HuggingFace Inc. team, Black Forest Labs and The InstantX Team. See the [Apache 2.0 license for Diffusers](DIFFUSERS-LICENSE.txt).
- [MMDetection](https://github.com/open-mmlab/mmdetection) is an optional external dependency. The GFL config generator references a local MMDetection checkout.
- Obtain [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev), detector weights, VisDrone and UAVDT separately from their respective providers. Their terms apply independently.

The included Apache license covers the attributed third-party material. It does not assign a license to the authors' original UAVGen code.

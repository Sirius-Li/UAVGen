# UAVGen · CVPR 2026

**Visual Prototype Conditioned Focal Region Generation for UAV-Based Object Detection**

Wenhao Li, Zimeng Wu, Yu Wu, Zehua Fu, and Jiaxin Chen

[Paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Visual_Prototype_Conditioned_Focal_Region_Generation_for_UAV-Based_Object_Detection_CVPR_2026_paper.pdf) · [Supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Li_Visual_Prototype_Conditioned_CVPR_2026_supplemental.pdf) · [arXiv](https://arxiv.org/abs/2604.02966)

UAVGen synthesizes labeled aerial images for training object detectors. Small objects occupy few pixels in a full scene. We cluster nearby objects, generate each dense region using visual prototypes and text, then tile generated regions on detector-sized canvases. A detector checks the resulting labels against the synthesized objects.

**Start here** · [Run a CPU test](#quick-start) · [Train and generate](#training-and-generation) · [Refine labels](#label-refinement) · [Detector training and transfer](docs/detection.md) · [Implementation notes](docs/implementation.md)

## Quick start

Run commands from the repository root. For the label refinement tests, Python 3.10–3.12 and the standard library are sufficient.

```bash
python -m unittest tests.test_label_refinement -v
```

For the complete pipeline, use a clean environment with a matching PyTorch and torchvision build. The following CPU example uses Python 3.12. For training on a GPU, install the appropriate CUDA build in place of the CPU wheels.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The offline integration test builds a miniature FLUX model with random weights. It extracts visual prototypes, crops two images, performs one optimizer step, reloads the checkpoint, generates crops, merges them and refines their labels using synthetic detector outputs. It checks the data flow without downloading weights. It does not measure detection accuracy.

## Training data

Use COCO-format bounding boxes in absolute pixels, ordered as `[x, y, width, height]`. Each image needs an integer ID, relative filename, width and height. Give each annotation a unique integer ID. Use the same category IDs throughout one dataset. Class IDs may be sparse. Only use the real training split to select prototypes and condition the generator.

| Local input | Contents |
| --- | --- |
| `data/train.json` | COCO training annotations, with filenames relative to `data/images/` |
| `data/images/` | Real training images |
| `data/real.bbox.json` | Detector predictions on those real images |
| `weights/FLUX.1-dev/` | Local [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) Diffusers directory, including the VAE, transformer, scheduler, both text encoders and their tokenizers |

Bring your own data and weights. The [detector bridge](docs/detection.md) can produce both prediction files. If you already have predictions, each file should be a JSON array like this one.

```json
[{"image_id": 12, "category_id": 3, "bbox": [40, 50, 18, 12], "score": 0.94}]
```

### Prepare the visual prototype bank

The first command finds real boxes supported by high-confidence, same-class detections. The second encodes the selected patches with the VAE, projects the features using PCA and keeps the half closest to each class centroid. Both commands expect new output directories.

```bash
python -m uavgen.prototypes extract \
  --real data/train.json --images data/images \
  --predictions data/real.bbox.json --output runs/patches
python -m uavgen.prototypes select \
  --source runs/patches --output runs/bank \
  --model weights/FLUX.1-dev --ratio 0.5 --pca 0.95
```

A prepared bank uses `runs/bank/<category_id>/*.jpg`. Each class used by the layouts needs at least one patch. See [selection and threshold details](docs/implementation.md) if a class has no patches.

### Prepare focal regions

```bash
python -m uavgen.regions crop \
  --annotations data/train.json --images data/images \
  --sizes 256 512 1024 --output runs/crops
```

This produces `runs/crops/images/`, a combined `train.json`, and one `train_<size>.json` per nonempty scale. The example trains on the three VisDrone crop sizes and generates only 256-pixel crops. For the archived UAVDT recipe use `--sizes 256` and its own inputs and prototype bank.

## Training and generation

The main recipe uses one BF16-capable GPU, one image per batch and eight accumulation steps. Set `--steps 1 --accumulate 1` for a short run. A full run uses 60,000 optimizer steps. Use a fresh output directory for each run.

```bash
python -m uavgen.cli train \
  --model weights/FLUX.1-dev --annotations runs/crops/train.json \
  --images runs/crops/images --prototypes runs/bank --output runs/train \
  --steps 60000 --save-every 3000 --accumulate 8 --lr 1e-5 --seed 42
```

The archived training entry point optimizes ControlNet only. This is the default here. Add `--joint-layout` to update the layout encoder too. Record this choice when comparing models. Use `--gradient-checkpointing` to trade computation for activation memory.

`runs/train/final/` contains `flux_controlnet/` and `layout_encoder/`. Intermediate directories named `checkpoint-<step>` have the same structure. Each pair holds model weights and configuration for inference. Optimizer state is excluded.

```bash
python -m uavgen.cli generate \
  --model weights/FLUX.1-dev --checkpoint runs/train/final \
  --annotations runs/crops/train_256.json --images runs/crops/images \
  --prototypes runs/bank --output runs/generated --seed 42 \
  --steps 28 --scale 0.6 --guidance 3.5
python -m uavgen.regions merge \
  --annotations runs/crops/train_256.json --images runs/generated/images \
  --output data/images/synthetic --spacing 10
```

The merged image root is `data/images/synthetic/images/`. Tiling translates each box to its new location. Run the detector on these **merged images** using `data/images/synthetic/layouts.json` for the image IDs. Save the predictions as `data/merged.bbox.json`. Predictions on individual crops use different coordinates.

## Label refinement

```bash
python tools/flux_uav/annotation_utils/label_postprocess_clsWise.py \
  --GT_json data/train.json --GE_json data/images/synthetic/layouts.json \
  --DET_json data/merged.bbox.json --out_json augmented.json \
  --img_relative_path synthetic/images \
  --true_conf 0.4 --high_conf 0.4 --low_conf 0.4 \
  --high_iou 0.5 --low_iou 0.3 --nms_threshold 0.5
```

The output is `data/augmented.json`, with image paths relative to `data/images/`. Relative output paths are resolved from the directory of `--GT_json`. Original training examples retain their IDs. Synthetic images and annotations receive new IDs. No image files are copied.

The first matching pass keeps boxes with strong overlap and can update their class. A second pass shifts unmatched boxes to nearby confident detections. Unmatched layout boxes are removed and confident extra detections are added. Class-agnostic non-maximum suppression removes duplicates. Matching uses input order, so preserve the detector's output order when comparing runs.

The confidence flags specify class-wise normal quantiles. The example values come from a 10% VisDrone recipe. A quantile of 0.4 does not impose a raw confidence cutoff of 0.4. For downstream training, see [GFL and cross-dataset use](docs/detection.md).

## Source and weights

See [third-party acknowledgments](third_party/README.md). This repository contains code and tests. Dataset annotations, pretrained weights and generated images are separate inputs.

## Citation

```bibtex
@inproceedings{Li_2026_CVPR_UAVGen,
  author = {Li, Wenhao and Wu, Zimeng and Wu, Yu and Fu, Zehua and Chen, Jiaxin},
  title = {Visual Prototype Conditioned Focal Region Generation for {UAV}-Based Object Detection},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2026},
  pages = {3772--3782}
}
```

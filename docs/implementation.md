# Implementation notes

This source distribution consolidates the image-layout research scripts. The commands in the [README](../README.md) use one local model directory and explicit paths for each dataset and prototype bank. No dataset builder or cluster scheduler is required.

## Source map

| Research component | Entry point in this repository |
| --- | --- |
| Detector filtering, object cropping and centroid selection | [prototypes.py](../uavgen/prototypes.py) |
| Focal crop extraction and label translation | [regions.py](../uavgen/regions.py) |
| VisDrone and UAVDT data builders | [data.py](../uavgen/data.py) |
| Visual and text conditioning | [layout.py](../uavgen/layout.py) |
| ControlNet training and the image-layout sampling loop | [cli.py](../uavgen/cli.py) and [flow.py](../uavgen/flow.py) |
| Detector-based annotation correction | [label_postprocess_clsWise.py](../tools/flux_uav/annotation_utils/label_postprocess_clsWise.py) |
| Downstream detector training and category transfer | [gfl.py](../uavgen/gfl.py) and [transfer.py](../uavgen/transfer.py) |

## Reproducing a run

Record the annotations, detector predictions, prototype bank, base model revision, seed and selected checkpoint. The command-line settings and class names are written to `run.json`. Keep paths and files specific to your machine out of version control.

**Which prototype bank?** The archived VisDrone multi-scale loader points to a random bank. The UAVDT 256-pixel loader points to a detector-filtered, clustered bank. A loader snapshot alone does not identify the bank used for a published result. The README demonstrates the prototype selection method. To run the random-bank ablation, provide a separate bank with the same category folders and record its origin.

**Which parameters change?** The recovered image-layout training script constructs its optimizer from ControlNet parameters only. The release freezes the other modules by default. With `--joint-layout`, gradients also update the layout encoder. That variant is a separate experiment. The FLUX transformer, VAE and text encoders remain frozen in both modes.

**Which prompts?** Class prompts use `An aerial image of <class>`. The archived scene prompt concatenates two occurrences of `with`. The default preserves that spelling. Pass `--clean-prompt` consistently to training and generation to use a single occurrence. Sorted category names and seeded per-image prototype choices make the loader deterministic. These choices can change sample order and exact generated pixels relative to cached datasets.

## From detections to crops

The real-image filter sorts scores within each class. It uses the score at zero-based index `floor(quantile * count)` as a strict lower bound. The default quantile is 0.8. For each ground-truth object, the first unused detection meeting the IoU threshold of 0.5 must agree on class and exceed the cutoff. A strict cutoff can leave small classes empty. Check the class mapping and score distribution before lowering the quantile. A class with identical scores requires a different detector output or an externally prepared bank.

The VAE encodes 64 × 64 RGB patches. Each class is processed separately. PCA retains 95% of the variance by default. The selection step ranks patches by Euclidean distance from the class centroid and keeps the requested fraction rounded up. Set `--pca 0` to skip PCA.

DBSCAN groups box centers with at least three samples by default. Its radius is 0.15 times the shorter image side. Crop origins are adjusted near boundaries and only fully enclosed boxes move into a crop. The loader conditions on the first 30 objects in annotation order. Empty layouts use learned padding slots. Per-scale output annotations retain all enclosed boxes for detector-based refinement.

## Model and loss

The network resizes crops to 512 × 512. Each sampled prototype is placed on a separate RGB canvas at its target box. The layout encoder fuses up to 30 canvases with a 1 × 1 × 1 convolution, then passes the fused image through the VAE. The text branch combines pooled class features with Fourier features of normalized box corners. Gated attention pools the object features. The pooled layout condition goes to ControlNet while the scene prompt conditions the FLUX transformer.

The default ControlNet uses four double-stream blocks and zero single-stream blocks. The foreground mask adds 2 to a baseline pixel weight of 1. The training objective sums weighted squared errors in packed latent space and divides by the sum of weights. Keeping this reduction explicit permits the same operation on PyTorch 2.5 and 2.6.

The merger groups crops by original image dimensions and crop size, tiles them on centered white canvases and translates the box coordinates. Each merged image has a new ID. A canvas may contain crops from multiple original images of the same size.

## Label refinement

The synthetic-image filter fits a normal distribution to each category's detector scores, using population standard deviation. It applies the three requested quantiles to class correction, addition and relaxed matching. A category with one score uses that score as its cutoff. Empty detections leave the real training set unchanged. The archived matching order and class-agnostic NMS are preserved. Bounding-box areas are recomputed after coordinate changes. Only bounding-box detection is supported.

Both `--out_json` and the older `--output` spelling are accepted. Use `--synthetic-only` to export just the refined synthetic images and annotations. This option leaves category mapping to the [transfer step](detection.md#transfer-uavdt-synthetic-examples-to-visdrone).

## Verification scope

The tests exercise the model and data path with synthetic inputs, random miniature weights and a CPU. They cover parameter updates, loss reduction, checkpoint reload, seeded sampling, coordinate transforms, category mapping and label refinement. Reproducing the paper's detection metrics requires the original inputs, full-size checkpoints and a separate detector evaluation. No benchmark values are inferred from these tests.

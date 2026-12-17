# Detection and cross-dataset use

## Export detections

The generator and detector can run in separate environments. Use an existing MMDetection 3.x environment for the bridge, with PyTorch, MMCV, MMEngine and Pillow. Run the commands below from the UAVGen root. Replace the detector configuration and checkpoint paths with a trusted pair trained on the corresponding real training split. The checkpoint's category names must match the COCO categories. The bridge maps labels by name, converts corner coordinates to COCO xywh and retains the detector's output order and confidence scores.

Run the first command **before prototype extraction**. Run the second **after merging synthetic crops**.

```bash
python -m uavgen.detect \
  --config detector/config.py --checkpoint detector/model.pth \
  --annotations data/train.json --images data/images \
  --output data/real.bbox.json
python -m uavgen.detect \
  --config detector/config.py --checkpoint detector/model.pth \
  --annotations data/images/synthetic/layouts.json --images data/images/synthetic/images \
  --output data/merged.bbox.json
```

Existing MMDetection `.bbox.json` files work too if image and category IDs match. A model trained on different classes needs an explicit mapping. Keep the same detector and filtering settings when comparing variants.

## Train a GFL detector

Use the GFL ResNet-50 FPN 1x configuration from a local MMDetection checkout. Define `MMDET` as that checkout's root. The example uses Bash and a 12-epoch schedule. Provide a held-out COCO validation split in `data/val.json` with filenames relative to `data/val_images/`. The category names and order must match the training JSON.

```bash
python -m uavgen.gfl \
  --base "$MMDET/configs/gfl/gfl_r50_fpn_1x_coco.py" \
  --train data/augmented.json --images data/images \
  --val data/val.json --val-images data/val_images \
  --output runs/detector/gfl_augmented.py
python "$MMDET/tools/train.py" runs/detector/gfl_augmented.py --work-dir runs/detector/augmented
```

Use `data/train.json` and fresh config and work paths for the baseline. Keep the validation split and training schedule fixed. The generated config contains absolute local paths. Regenerate it after moving the data.

## Transfer UAVDT synthetic examples to VisDrone

First refine the UAVDT layouts in their own category space. Add `--synthetic-only` to the [refinement command](../README.md#label-refinement), set `--out_json refined_uavdt.json` and use the desired relative image prefix. Use the UAVDT training JSON for `--GT_json`. The output contains only refined synthetic examples.

```bash
python -m uavgen.transfer \
  --real data/visdrone/train.json --synthetic data/uavdt/refined_uavdt.json \
  --prefix uavdt --output data/visdrone/augmented.json
```

The transfer step maps car, truck and bus by name. It preserves the VisDrone category table and allocates fresh IDs. The prefix is prepended to the paths already written during refinement. For example, `synthetic/images/merged_1.jpg` becomes `uavdt/synthetic/images/merged_1.jpg`. The image must exist at that path under the target detector's image root.

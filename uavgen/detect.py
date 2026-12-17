"""Optional MMDetection 3.x bridge. Export COCO detections in the layout image frame."""

import argparse
from pathlib import Path

from .coco import load, write


def class_map(classes, categories):
    by_name = {cat["name"].strip().casefold(): k for k, cat in categories.items()}
    if len(by_name) != len(categories):
        raise ValueError("Each category must have a distinct name")
    keys = [c.strip().casefold() for c in classes]
    if len(set(keys)) != len(keys) or set(keys) != set(by_name):
        raise ValueError(
            f"Detector class names {classes} do not match the annotations {list(by_name)}"
        )
    return [by_name[key] for key in keys]


def export_rows(img, boxes, scores, labels, mapping):
    rows = []
    for (x1, y1, x2, y2), score, label in zip(boxes, scores, labels, strict=True):
        if not 0 <= label < len(mapping):
            raise ValueError(f"Detector class index out of range: {label}")
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img["width"], x2), min(img["height"], y2)
        if x2 > x1 and y2 > y1:
            rows.append(
                dict(
                    image_id=img["id"],
                    category_id=mapping[label],
                    bbox=[x1, y1, x2 - x1, y2 - y1],
                    score=score,
                )
            )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "checkpoint", "images", "annotations", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    opts = p.parse_args()
    from mmdet.apis import inference_detector, init_detector
    from tqdm import tqdm

    images, categories, _ = load(opts.annotations)
    model = init_detector(str(opts.config), str(opts.checkpoint), device=opts.device)
    mapping = class_map(model.dataset_meta["classes"], categories)
    results = []
    for img in tqdm(images.values(), desc="Detection"):
        sample = inference_detector(model, str(opts.images / img["file_name"]))
        if tuple(sample.ori_shape[:2]) != (img["height"], img["width"]):
            raise ValueError(f"Image size differs from JSON for {img['file_name']}")
        preds = sample.pred_instances.cpu()
        results.extend(
            export_rows(
                img, preds.bboxes.tolist(), preds.scores.tolist(), preds.labels.tolist(), mapping
            )
        )
    write(opts.output, results)


if __name__ == "__main__":
    main()

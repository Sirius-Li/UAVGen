"""Refine UAVGen layout annotations with detections and merge them into a COCO training set.

The two matching passes preserve the order of the source implementation.
Detector boxes use absolute COCO xywh coordinates. No images are loaded.
"""

import argparse
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from statistics import NormalDist, fmean, pstdev


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--GT_json", required=True, type=Path, help="Real COCO training split.")
    p.add_argument("--GE_json", required=True, type=Path, help="Layouts for the generated images.")
    p.add_argument("--DET_json", required=True, type=Path, help="Flat list of detector results.")
    p.add_argument(
        "--out_json",
        "--output",
        required=True,
        type=Path,
        help="Absolute path or a path relative to the real annotations directory.",
    )
    p.add_argument(
        "--img_relative_path", default="ge", help="Image prefix under the training root."
    )
    p.add_argument("--high_iou", type=float, default=0.5)
    p.add_argument("--low_iou", type=float, default=0.3)
    p.add_argument("--true_conf", type=float, default=0.95, help="Class correction quantile.")
    p.add_argument("--high_conf", type=float, default=0.7, help="New detection quantile.")
    p.add_argument("--low_conf", type=float, default=0.3, help="Relaxed match quantile.")
    p.add_argument("--nms_threshold", type=float, default=0.5)
    p.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Save refined synthetic annotations without the real images.",
    )
    return p


def indexed(items, key):
    result = {obj["id"]: obj for obj in items}
    if len(result) != len(items):
        raise ValueError(f"Duplicate IDs in {key}")
    return result


def group_by_image(items, imgs, categories):
    groups = defaultdict(list)
    for item in items:
        if item["image_id"] not in imgs or item["category_id"] not in categories:
            raise ValueError(f"Unknown image or category ID in {item}")
        x, y, w, h = item["bbox"]
        if not all(map(math.isfinite, (x, y, w, h))) or min(w, h) <= 0:
            raise ValueError(f"Invalid xywh box {item['bbox']}")
        groups[item["image_id"]].append(item)
    return groups


def thresholds(predictions, opts):
    """Normal quantiles per category, with the population standard deviation."""
    scores = defaultdict(list)
    for row in predictions:
        score = row["score"]
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Expected a finite detection score in [0, 1]")
        scores[row["category_id"]].append(score)
    quantiles = (opts.true_conf, opts.high_conf, opts.low_conf)
    if not all(0 < p < 1 for p in quantiles):
        raise ValueError("All confidence quantiles must be strictly between 0 and 1")
    z = [NormalDist().inv_cdf(p) for p in quantiles]
    result = {}
    for cls, values in scores.items():
        mean, sigma = fmean(values), pstdev(values)
        result[cls] = tuple(mean + sigma * q for q in z)
    return result


def iou(a, b):
    x, y, w, h = a
    u, v, r, s = b
    inter = max(0, min(x + w, u + r) - max(x, u)) * max(0, min(y + h, v + s) - max(y, v))
    return inter / (w * h + r * s - inter)


def nms(annotations, cutoff):
    """Class-agnostic NMS. Original layout boxes without scores have priority."""
    keep = []
    for ann in sorted(annotations, key=lambda a: a.get("score", 1.0), reverse=True):
        if all(iou(ann["bbox"], prev["bbox"]) < cutoff for prev in keep):
            keep.append(ann)
    return keep


def refine_image(layouts, detections, limits, opts):
    # The first pass claims high-overlap detections in file order. The second
    # pass may move remaining layout boxes to confident nearby detections.
    used, matched, moved = set(), [], []
    remaining = layouts
    for strict, minimum in ((True, opts.high_iou), (False, opts.low_iou)):
        unmatched = []
        for original in remaining:
            for j, det in enumerate(detections):
                if j in used or iou(original["bbox"], det["bbox"]) < minimum:
                    continue
                correction, _, relaxed = limits[det["category_id"]]
                if not strict and det["score"] < relaxed:
                    continue
                row = dict(original)
                if not strict:
                    row["bbox"] = det["bbox"]
                    row.pop("segmentation", None)
                if det["score"] > correction:
                    row["category_id"] = det["category_id"]
                (matched if strict else moved).append(row)
                used.add(j)
                break
            else:
                unmatched.append(original)
        remaining = unmatched
    added = [
        dict(det)
        for j, det in enumerate(detections)
        if j not in used and det["score"] >= limits[det["category_id"]][1]
    ]
    return nms(matched + added + moved, opts.nms_threshold)


def refine(gt, generated, detections, opts):
    if not 0 <= opts.low_iou <= opts.high_iou <= 1 or not 0 < opts.nms_threshold <= 1:
        raise ValueError("Require 0 <= low_iou <= high_iou <= 1 and 0 < nms_threshold <= 1")
    if not isinstance(detections, list):
        raise ValueError("DET_json must contain a flat list of detections")
    categories = indexed(gt["categories"], "GT categories")
    images = indexed(generated["images"], "generated images")
    for cat in generated.get("categories", []):
        if cat["id"] not in categories or cat.get("name") != categories[cat["id"]].get("name"):
            raise ValueError("Generated categories must match the real split by ID and name")
    layouts = group_by_image(generated["annotations"], images, categories)
    dets = group_by_image(detections, images, categories)
    limits = thresholds(detections, opts)
    out = dict(gt, images=list(gt["images"]), annotations=list(gt["annotations"]))
    next_img = max(indexed(gt["images"], "GT images"), default=0) + 1
    next_ann = max(indexed(gt["annotations"], "GT annotations"), default=0) + 1
    if opts.synthetic_only:
        out["images"], out["annotations"] = [], []
    # Use only image IDs with layout annotations, as in the training pipeline.
    for key in sorted(layouts):
        rows = refine_image(layouts[key], dets[key], limits, opts)
        if not rows:
            continue
        img = images[key]
        rel = PurePosixPath(
            opts.img_relative_path.replace("\\", "/"), img["file_name"].replace("\\", "/")
        )
        if rel.is_absolute() or ".." in rel.parts or ":" in str(rel):
            raise ValueError(f"Unsafe image filename {rel}")
        out["images"].append(dict(img, id=next_img, file_name=str(rel)))
        for row in rows:
            row.pop("confidence", None)
            row.setdefault("iscrowd", 0)
            row.update(id=next_ann, image_id=next_img, area=row["bbox"][2] * row["bbox"][3])
            out["annotations"].append(row)
            next_ann += 1
        next_img += 1
    return out


def main():
    opts = parser().parse_args()
    sources = [opts.GT_json, opts.GE_json, opts.DET_json]
    dest = (opts.GT_json.parent / opts.out_json).resolve()
    if any(dest == src.resolve() for src in sources):
        raise ValueError("Output must be different from all three input files")
    result = refine(*(json.loads(p.read_text(encoding="utf-8-sig")) for p in sources), opts)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=dest.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, allow_nan=False)
        os.replace(temp, dest)
    finally:
        Path(temp).unlink(missing_ok=True)
    print(f"Saved {len(result['images'])} images and {len(result['annotations'])} boxes to {dest}")


if __name__ == "__main__":
    main()

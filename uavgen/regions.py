"""Prepare dense square crops or tile generated crops on detector-sized canvases."""

import argparse
from collections import defaultdict
from pathlib import Path

from PIL import Image

from .coco import annotation, load, open_rgb, save_image, write


def windows(rows, width, height, side, minimum, eps):
    import numpy as np
    from sklearn.cluster import DBSCAN

    if len(rows) < minimum or min(width, height) < side:
        return
    centers = np.asarray([(x + w / 2, y + h / 2) for x, y, w, h in (r["bbox"] for r in rows)])
    labels = DBSCAN(eps=min(width, height) * eps, min_samples=minimum).fit_predict(centers)
    seen = set()
    for label in sorted(set(labels) - {-1}):
        points = centers[labels == label]
        cx, cy = points.mean(axis=0)

        def clamp(x, y):
            return (int(max(0, min(width - side, x))), int(max(0, min(height - side, y))))

        def count(origin):
            x, y = origin
            return int(
                (
                    (points[:, 0] >= x)
                    & (points[:, 0] <= x + side)
                    & (points[:, 1] >= y)
                    & (points[:, 1] <= y + side)
                ).sum()
            )

        center = clamp(cx - side / 2, cy - side / 2)
        if count(center) < minimum:
            radius = min(50, side // 2)
            offsets = range(-radius, radius + 1, 10)
            candidates = [clamp(center[0] + dx, center[1] + dy) for dx in offsets for dy in offsets]
            center = max([center] + candidates, key=count)
        if center not in seen:
            seen.add(center)
            yield center


def crop(annotations, images, output, sizes, minimum=3, eps=0.15):
    src, cats, groups = load(annotations)
    result = dict(images=[], annotations=[], categories=list(cats.values()))
    if not 0 < eps <= 1 or minimum < 1:
        raise ValueError("Invalid clustering parameters")
    for side in dict.fromkeys(sizes):
        if side <= 0:
            raise ValueError("Crop sides must be positive")
        per_size = dict(images=[], annotations=[], categories=result["categories"])
        for image_id, img in src.items():
            rows = [r for r in groups[image_id] if not r.get("iscrowd")]
            original = None
            for x, y in windows(rows, img["width"], img["height"], side, minimum, eps):
                kept = []
                for row in rows:
                    left, top, w, h = row["bbox"]
                    if x <= left and y <= top and left + w <= x + side and top + h <= y + side:
                        kept.append(row)
                if original is None:
                    original = open_rgb(images, img)
                idx = len(result["images"]) + 1
                name = f"{side}/{idx:08d}.jpg"
                save_image(original.crop((x, y, x + side, y + side)), output / "images", name)
                record = dict(
                    id=idx,
                    file_name=name,
                    width=side,
                    height=side,
                    original_id=image_id,
                    original_width=img["width"],
                    original_height=img["height"],
                    crop_origin=[x, y],
                )
                if "caption" in img:
                    record["caption"] = img["caption"]
                for dest in (result, per_size):
                    dest["images"].append(record)
                for row in kept:
                    item = annotation(row, idx, len(result["annotations"]) + 1, -x, -y)
                    result["annotations"].append(item)
                    per_size["annotations"].append(item)
        if per_size["images"]:
            write(output / f"train_{side}.json", per_size)
    if not result["images"]:
        raise ValueError("No valid dense crops. Check scale, density and object count limits.")
    write(output / "train.json", result)
    return result


def merge(annotations, images, output, spacing=10):
    if spacing < 0:
        raise ValueError("Spacing must be nonnegative")
    src, cats, groups = load(annotations)
    buckets = defaultdict(list)
    for img in src.values():
        buckets[
            tuple(img[k] for k in ("original_width", "original_height", "width", "height"))
        ].append(img)
    result = dict(images=[], annotations=[], categories=list(cats.values()))
    for (width, height, w, h), records in buckets.items():
        # Preserve the margins of the original tiling code, including the final partial grid.
        cols = max(1, (width - spacing) // (w + spacing))
        rows = max(1, (height - spacing) // (h + spacing))
        if width < w or height < h:
            raise ValueError("Crop is larger than the canvas")
        left = (width - cols * w - (cols - 1) * spacing) // 2
        top = (height - rows * h - (rows - 1) * spacing) // 2
        for start in range(0, len(records), rows * cols):
            canvas = Image.new("RGB", (width, height), "white")
            idx = len(result["images"]) + 1
            filename = f"merged_{idx}.jpg"
            for pos, img in enumerate(records[start : start + rows * cols]):
                y, x = divmod(pos, cols)
                x, y = left + x * (w + spacing), top + y * (h + spacing)
                canvas.paste(open_rgb(images, img), (x, y))
                for row in groups[img["id"]]:
                    result["annotations"].append(
                        annotation(row, idx, len(result["annotations"]) + 1, x, y)
                    )
            save_image(canvas, output / "images", filename)
            result["images"].append(dict(id=idx, width=width, height=height, file_name=filename))
    if not result["images"]:
        raise ValueError("No crops to merge")
    write(output / "layouts.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for action in ("crop", "merge"):
        sub = commands.add_parser(action)
        for arg in ("annotations", "images", "output"):
            sub.add_argument("--" + arg, type=Path, required=True)
        if action == "crop":
            sub.add_argument("--sizes", nargs="+", type=int, default=[256, 512, 1024])
            sub.add_argument("--minimum", type=int, default=3)
            sub.add_argument("--eps", type=float, default=0.15)
        else:
            sub.add_argument("--spacing", type=int, default=10)
    opts = vars(p.parse_args())
    fn = crop if opts.pop("command") == "crop" else merge
    result = fn(**opts)
    print(f"{len(result['images'])} images, {len(result['annotations'])} boxes")


if __name__ == "__main__":
    main()

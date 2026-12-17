"""Add refined UAVDT synthetic boxes to a VisDrone training split by category name."""

import argparse
from pathlib import Path

from .coco import annotation, load, read, relative, write


def transfer(real, synthetic, output, prefix=""):
    targets, cats, _ = load(real)
    sources, labels, groups = load(synthetic)
    result = read(real)
    names = {cat["name"].strip().casefold(): k for k, cat in cats.items()}
    if len(names) != len(cats):
        raise ValueError("Duplicate category name in target data")
    mapping = {}
    for k, cat in labels.items():
        name = cat["name"].strip().casefold()
        if name in ("car", "truck", "bus") and name in names:
            mapping[k] = names[name]
    image_id = max(targets, default=0) + 1
    box_id = max((a["id"] for a in result["annotations"]), default=0) + 1
    existing = {img["file_name"] for img in targets.values()}
    for key, img in sources.items():
        rows = [row for row in groups[key] if row["category_id"] in mapping]
        if not rows:
            continue
        filename = relative(str(Path(prefix) / img["file_name"]))
        if filename in existing:
            raise ValueError(f"Duplicate image path: {filename}")
        existing.add(filename)
        result["images"].append(dict(img, id=image_id, file_name=filename))
        for row in rows:
            item = annotation(row, image_id, box_id)
            item["category_id"] = mapping[row["category_id"]]
            result["annotations"].append(item)
            box_id += 1
        image_id += 1
    if len(result["images"]) == len(targets):
        raise ValueError("No shared car, truck or bus annotations")
    write(output, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("real", "synthetic", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--prefix", default="", help="Extra relative prefix for the generated image paths."
    )
    transfer(**vars(p.parse_args()))


if __name__ == "__main__":
    main()

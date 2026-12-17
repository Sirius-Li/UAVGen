"""COCO bounding-box I/O shared by the data preparation commands."""

import json
from pathlib import Path, PurePosixPath

from PIL import Image

from tools.flux_uav.annotation_utils.label_postprocess_clsWise import (
    group_by_image,
    indexed,
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, allow_nan=False, indent=2)


def relative(name):
    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or ":" in name or not path.name:
        raise ValueError(f"Invalid relative filename {name}")
    return str(path)


def load(path):
    data = read(path)
    images = indexed(data["images"], "images")
    categories = indexed(data["categories"], "categories")
    indexed(data["annotations"], "annotations")
    anns = group_by_image(data["annotations"], images, categories)
    for img in images.values():
        img["file_name"] = relative(img["file_name"])
        if min(img["width"], img["height"]) <= 0:
            raise ValueError(f"Invalid dimensions for {img['file_name']}")
    return images, categories, anns


def open_rgb(root, img):
    path = Path(root) / relative(img["file_name"])
    with Image.open(path) as src:
        if src.size != (img["width"], img["height"]):
            raise ValueError(f"Image and COCO dimensions differ for {path}")
        return src.convert("RGB")


def save_image(image, root, name):
    dest = Path(root) / relative(name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    image.save(dest, quality=95)


def annotation(row, img_id, ann_id, dx=0, dy=0):
    x, y, w, h = row["bbox"]
    return dict(
        image_id=img_id,
        id=ann_id,
        bbox=[x + dx, y + dy, w, h],
        category_id=row["category_id"],
        area=w * h,
        iscrowd=row.get("iscrowd", 0),
    )

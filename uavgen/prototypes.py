"""Select visual prototypes from real training images and detector predictions."""

import argparse
from collections import defaultdict
from math import ceil, isfinite
from pathlib import Path

import numpy as np
from PIL import Image

from tools.flux_uav.annotation_utils.label_postprocess_clsWise import (
    group_by_image,
    iou,
    nms,
)

from .coco import load, open_rgb, read, save_image


def candidates(real, predictions, quantile=0.8, overlap=0.5):
    """Apply the empirical per-class cutoff and first-overlap rule from process_det.py."""
    if not 0 <= quantile < 1 or not 0 < overlap <= 1:
        raise ValueError("Check the score quantile and IoU threshold")
    images, categories, targets = load(real)
    detections = read(predictions)
    groups = group_by_image(detections, images, categories)
    scores = defaultdict(list)
    for det in detections:
        value = det["score"]
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid detector score")
        scores[det["category_id"]].append(value)
    limits = {k: sorted(v)[int(len(v) * quantile)] for k, v in scores.items()}
    for key, labels in targets.items():
        used, accepted = set(), []
        for label in labels:
            if label.get("iscrowd"):
                continue
            for j, det in enumerate(groups[key]):
                if j in used or iou(label["bbox"], det["bbox"]) < overlap:
                    continue
                cls = det["category_id"]
                if cls == label["category_id"] and det["score"] > limits[cls]:
                    used.add(j)
                    accepted.append(label)
                break
        if accepted:
            yield images[key], nms(accepted, 0.5)


def extract(real, predictions, images, output, quantile=0.8, overlap=0.5):
    count = 0
    for img, rows in candidates(real, predictions, quantile, overlap):
        image = open_rgb(images, img)
        for row in rows:
            x, y, w, h = row["bbox"]
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(image.width, int(x + w)), min(image.height, int(y + h))
            if x2 <= x1 or y2 <= y1:
                continue
            patch = image.crop((x1, y1, x2, y2)).resize((64, 64), Image.Resampling.LANCZOS)
            name = f"{int(row['category_id'])}/{int(img['id'])}_{int(row['id'])}.jpg"
            save_image(patch, output, name)
            count += 1
    if not count:
        raise ValueError(
            "No prototypes passed the strict confidence cutoff. Check category IDs and detector scores."
        )
    return count


def rank(features, ratio=0.5, pca=0.95):
    if not 0 < ratio <= 1 or not 0 <= pca < 1 or len(features) == 0:
        raise ValueError("Use a positive selection ratio and a PCA variance in [0, 1)")
    if pca and len(features) > 1 and np.any(features.std(axis=0) > 0):
        from sklearn.decomposition import PCA

        features = PCA(n_components=pca, svd_solver="full").fit_transform(features)
    distance = np.linalg.norm(features - features.mean(axis=0), axis=1)
    return np.argsort(distance, kind="stable")[: ceil(len(features) * ratio)]


def select(source, output, vae, ratio=0.5, pca=0.95, batch_size=32):
    import shutil

    import torch
    from torchvision.transforms.functional import to_tensor

    files = sorted(path for path in source.iterdir() if path.is_dir() and path.name.isdecimal())
    if output.exists():
        raise FileExistsError(output)
    count = 0
    for folder in files:
        paths = sorted(folder.glob("*.jpg"))
        if not paths:
            continue
        embeds = []
        for start in range(0, len(paths), batch_size):
            batch = []
            for path in paths[start : start + batch_size]:
                with Image.open(path) as image:
                    batch.append(to_tensor(image.convert("RGB")) * 2 - 1)
            with torch.no_grad():
                z = vae.encode(torch.stack(batch).to(vae.device, vae.dtype)).latent_dist.sample()
                z = (z - vae.config.shift_factor) * vae.config.scaling_factor
                embeds.append(z.flatten(1).float().cpu().numpy())
        selected = rank(np.concatenate(embeds), ratio, pca)
        dest = output / folder.name
        dest.mkdir(exist_ok=False, parents=True)
        for index in selected:
            shutil.copyfile(paths[index], dest / paths[index].name)
            count += 1
    if not count:
        raise ValueError("No prototype images found")
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    crop = sub.add_parser("extract")
    for arg in ("real", "predictions", "images", "output"):
        crop.add_argument("--" + arg, type=Path, required=True)
    crop.add_argument("--quantile", type=float, default=0.8)
    crop.add_argument("--overlap", type=float, default=0.5)
    nearest = sub.add_parser("select")
    for arg in ("source", "output", "model"):
        nearest.add_argument("--" + arg, type=Path, required=True)
    nearest.add_argument("--ratio", type=float, default=0.5)
    nearest.add_argument("--pca", type=float, default=0.95)
    nearest.add_argument("--batch-size", type=int, default=32)
    nearest.add_argument("--seed", type=int, default=42)
    opts = vars(p.parse_args())
    if opts.pop("stage") == "extract":
        if opts["output"].exists():
            raise FileExistsError(opts["output"])
        count = extract(**opts)
    else:
        import torch
        from diffusers import AutoencoderKL

        torch.manual_seed(opts.pop("seed"))
        vae = AutoencoderKL.from_pretrained(
            opts.pop("model"), subfolder="vae", local_files_only=True
        )
        vae.eval().to("cuda" if torch.cuda.is_available() else "cpu")
        count = select(vae=vae, **opts)
    print(f"Wrote {count} object crops")


if __name__ == "__main__":
    main()

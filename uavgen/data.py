"""A COCO loader for the image-layout variant of UAVGen."""

import random
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from .coco import load, open_rgb


class LayoutData(torch.utils.data.Dataset):
    def __init__(
        self,
        annotations,
        images,
        prototypes,
        resolution=512,
        slots=30,
        clean_prompt=False,
        foreground_weight=2.0,
        seed=42,
    ):
        src, cats, self.annotations = load(annotations)
        self.records = list(src.values())
        self.root, self.res, self.slots = images, resolution, slots
        self.clean_prompt, self.weight, self.seed = clean_prompt, foreground_weight, seed
        if not src or not cats or resolution % 16 or resolution <= 0:
            raise ValueError(
                "Expected a nonempty dataset and a positive resolution divisible by 16"
            )
        self.labels = {c: i for i, c in enumerate(sorted(cats))}
        self.names = [cats[c]["name"] for c in self.labels]
        self.bank = {c: sorted((Path(prototypes) / str(c)).glob("*.jpg")) for c in cats}
        for img in self.records:
            rows = self.annotations[img["id"]]
            for row in rows[:slots]:
                if not self.bank[row["category_id"]]:
                    raise ValueError(f"No prototypes for category {row['category_id']}")
                x, y, w, h = row["bbox"]
                if x < 0 or y < 0 or x + w > img["width"] + 1e-4 or y + h > img["height"] + 1e-4:
                    raise ValueError(f"Out-of-bounds layout in {img['file_name']}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        img = self.records[index]
        n, side = self.slots, self.res
        values = torch.zeros(n, 3, side, side)
        boxes, classes, valid = torch.zeros(n, 4), torch.zeros(n, dtype=torch.long), torch.zeros(n)
        weights = torch.ones(side // 8, side // 8)
        sx, sy = side / img["width"], side / img["height"]
        rows = self.annotations[img["id"]][:n]
        rng = random.Random(f"{self.seed}:{img['id']}")
        names = sorted({self.names[self.labels[r["category_id"]]] for r in rows})
        # Preserve the historical prompt's duplicate word for saved checkpoints.
        prompt = f"An aerial image, resolution {img['width']}, with"
        if names:
            prompt += (" " if self.clean_prompt else "with ") + ", ".join(names)
        for slot, row in enumerate(rows):
            cls = row["category_id"]
            x, y, w, h = row["bbox"]
            x, y, w, h = x * sx, y * sy, w * sx, h * sy
            boxes[slot] = torch.tensor([x, y, w, h])
            classes[slot], valid[slot] = self.labels[cls], 1
            left, top, right, bottom = (int(z / 8 + 0.5) for z in (x, y, x + w, y + h))
            weights[top:bottom, left:right] = 1 + self.weight
            with Image.open(rng.choice(self.bank[cls])) as patch:
                canvas = Image.new("RGB", (side, side))
                if int(w) > 0 and int(h) > 0:
                    canvas.paste(
                        patch.convert("RGB").resize((int(w), int(h)), Image.Resampling.LANCZOS),
                        (int(x), int(y)),
                    )
            region = (int(x), int(y), int(x + w), int(y + h))
            if region[2] > region[0] and region[3] > region[1]:
                values[slot, :, region[1] : region[3], region[0] : region[2]] = (
                    to_tensor(canvas.crop(region)) * 2 - 1
                )
        real = open_rgb(self.root, img).resize((side, side), Image.Resampling.BILINEAR)
        return dict(
            pixels=to_tensor(real) * 2 - 1,
            canvases=values,
            boxes=boxes,
            classes=classes,
            valid=valid,
            weights=weights,
            prompt=prompt,
            name=img["file_name"],
            width=img["width"],
            height=img["height"],
        )

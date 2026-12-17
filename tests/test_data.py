"""Small synthetic COCO fixtures for preprocessing, prototype selection and tiling."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from tests.test_flow import tiny
from uavgen.coco import write
from uavgen.data import LayoutData
from uavgen.prototypes import extract, rank, select
from uavgen.regions import crop, merge


def fixture(root):
    (root / "input").mkdir()
    data = dict(images=[], annotations=[], categories=[dict(id=7, name="truck")])
    detections = []
    for i in range(1, 3):
        name = f"{i}.jpg"
        Image.new("RGB", (96, 96), (200, 80 * i, 10)).save(root / "input" / name)
        data["images"].append(dict(id=i, file_name=name, width=96, height=96))
        for x in [20, 28, 36]:
            box = [x, 27, 6, 6]
            idx = len(detections) + 1
            data["annotations"].append(dict(id=idx, image_id=i, bbox=box, area=36, category_id=7))
            detections.append(dict(image_id=i, category_id=7, bbox=box, score=idx / 7))
    write(root / "gt.json", data)
    write(root / "pred.json", detections)
    return data


class TestData(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = fixture(self.root)

    def test_prototypes_and_layouts(self):
        d = self.root
        n = extract(d / "gt.json", d / "pred.json", d / "input", d / "patches", quantile=0.4)
        self.assertEqual(n, 3)
        self.assertEqual(len(list((d / "patches/7").glob("*.jpg"))), 3)
        base, *_ = tiny()
        self.assertEqual(select(d / "patches", d / "bank", base.vae), 2)
        samples = LayoutData(d / "gt.json", d / "input", d / "bank", resolution=64, slots=5)
        a = samples[0]
        self.assertEqual(tuple(a["canvases"].shape), (5, 3, 64, 64))
        self.assertEqual(a["valid"].tolist(), [1.0, 1.0, 1.0, 0.0, 0.0])
        self.assertEqual(a["classes"].sum().item(), 0)
        self.assertEqual(a["canvases"][3:].abs().sum().item(), 0)
        self.assertAlmostEqual(a["boxes"][0, 0].item(), 20 * 64 / 96, places=5)
        self.assertEqual(set(a["weights"].flatten().tolist()), {1.0, 3.0})
        self.assertEqual(a["prompt"], "An aerial image, resolution 96, withwith truck")
        np.testing.assert_array_equal(rank(np.array([[0.0], [1.0], [8.0]]), 0.3, 0), [1])

    def test_crop_merge_geometry(self):
        d = self.root
        crops = crop(d / "gt.json", d / "input", d / "regions", [32, 64])
        self.assertEqual(len(crops["images"]), 4)
        self.assertEqual(crops["images"][0]["crop_origin"], [15, 14])
        self.assertEqual(crops["annotations"][0]["bbox"], [5, 13, 6, 6])
        merged = merge(d / "regions/train_32.json", d / "regions/images", d / "tiles", spacing=4)
        self.assertEqual(len(merged["images"]), 1)
        self.assertEqual(len(merged["annotations"]), 6)
        self.assertEqual(merged["annotations"][0]["bbox"], [19, 27, 6, 6])
        self.assertEqual(merged["annotations"][3]["bbox"], [55, 27, 6, 6])
        with Image.open(d / "tiles/images/merged_1.jpg") as img:
            self.assertEqual(img.size, (96, 96))
            self.assertGreater(img.getpixel((55, 27))[1], img.getpixel((19, 27))[1] + 35)

    def test_empty_and_overflow_slots(self):
        d = self.root
        extract(d / "gt.json", d / "pred.json", d / "input", d / "patches", quantile=0.4)
        self.data["annotations"] = self.data["annotations"][:3]
        write(d / "mixed.json", self.data)
        data = LayoutData(d / "mixed.json", d / "input", d / "patches", resolution=32, slots=2)
        self.assertEqual(data[0]["valid"].sum().item(), 2)
        self.assertEqual(data[1]["valid"].sum().item(), 0)
        self.assertEqual(data[1]["weights"].max().item(), 1)

    def test_missing_prototypes_stop_before_training(self):
        d = self.root
        with self.assertRaisesRegex(ValueError, "category 7"):
            LayoutData(d / "gt.json", d / "input", d / "missing")

    def test_unsafe_filename(self):
        d = self.root
        self.data["images"][0]["file_name"] = "../image.png"
        write(d / "unsafe.json", self.data)
        with self.assertRaisesRegex(ValueError, "Invalid relative"):
            crop(d / "unsafe.json", d / "input", d / "out", [32])

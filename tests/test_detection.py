import tempfile
import unittest
from pathlib import Path

from uavgen.coco import write
from uavgen.detect import class_map, export_rows
from uavgen.transfer import transfer


class TestDetection(unittest.TestCase):
    def test_detector_order_and_bounds(self):
        mapping = class_map(["bus", "car"], {2: {"name": "Car"}, 6: {"name": "bus"}})
        outputs = export_rows(
            dict(id=8, width=20, height=10),
            [[-1, 2, 22, 8], [1, 1, 1, 2]],
            [0.7, 0.8],
            [1, 0],
            mapping,
        )
        self.assertEqual(outputs, [dict(image_id=8, category_id=2, bbox=[0, 2, 20, 6], score=0.7)])
        with self.assertRaises(ValueError):
            class_map(["bus"], {1: {"name": "truck"}})

    def test_transfer_by_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            img = dict(id=1, file_name="example.jpg", width=32, height=32)
            row = dict(image_id=1, id=1, bbox=[0, 0, 2, 3], category_id=13)
            dst = dict(images=[img], annotations=[row], categories=[dict(id=13, name="car")])
            src = dict(
                images=[img],
                annotations=[dict(row, category_id=0)],
                categories=[dict(id=0, name="Car")],
            )
            write(d / "real.json", dst)
            write(d / "synth.json", src)
            result = transfer(d / "real.json", d / "synth.json", d / "merged.json", "uavdt")
            self.assertEqual(result["categories"], dst["categories"])
            self.assertEqual(result["images"][1]["file_name"], "uavdt/example.jpg")
            self.assertEqual(
                result["annotations"][1], dict(row, id=2, image_id=2, iscrowd=0, area=6)
            )

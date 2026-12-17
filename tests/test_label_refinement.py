"""CPU-only integration checks for UAVGen's detector-based label refinement."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/flux_uav/annotation_utils/label_postprocess_clsWise.py"


def box(x, category, index=None, *, score=None, width=10):
    record = dict(image_id=1, bbox=[x, 0, width, 10], category_id=category)
    if score is None:
        record.update(id=index, area=width * 10, iscrowd=0)
    else:
        record["score"] = score
    return record


class TestRefinement(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        cats = [{"id": 0, "name": "car"}, {"id": 1, "name": "bus"}]
        self.gt = dict(
            categories=cats,
            images=[dict(id=8, file_name="real.jpg")],
            annotations=[dict(box(10, 0, 12), image_id=8)],
        )
        self.layout = dict(
            categories=[dict(cat) for cat in cats],
            images=[dict(id=1, file_name="synthetic.jpg")],
            annotations=[box(0, 0, 1), box(30, 0, 2), box(65, 0, 3), box(95, 0, 4)],
        )
        self.pred = [
            box(0, 1, score=0.98),  # wrong class in layout
            box(34, 0, score=0.90),  # IoU 6/14 in the relaxed match interval
            box(140, 1, score=0.90),  # extra object
            box(141, 1, score=0.86),  # duplicate of extra object
            box(190, 0, score=0.01),  # weak detection
            box(95, 0, score=0.70),  # exact match
            box(205, 1, score=0.01),
        ]

    def refine(self, output_flag="--out_json", extra=()):
        for name, obj in [("gt", self.gt), ("ge", self.layout), ("det", self.pred)]:
            (self.root / (name + ".json")).write_text(json.dumps(obj), encoding="utf-8")
        cmd = [
            sys.executable,
            str(SCRIPT),
            "--GT_json",
            str(self.root / "gt.json"),
            "--GE_json",
            str(self.root / "ge.json"),
            "--DET_json",
            str(self.root / "det.json"),
            "--img_relative_path",
            "synth",
            "--true_conf",
            "0.4",
            "--high_conf",
            "0.4",
            "--low_conf",
            "0.4",
            "--high_iou",
            "0.5",
            "--low_iou",
            "0.3",
            "--nms_threshold",
            "0.5",
            output_flag,
            "merged.json",
        ]
        cmd.extend(extra)
        proc = subprocess.run(cmd, cwd=self.root, capture_output=True, text=True, timeout=40)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for name, original in [("gt", self.gt), ("ge", self.layout), ("det", self.pred)]:
            self.assertEqual(json.loads((self.root / (name + ".json")).read_text()), original)
        return json.loads((self.root / "merged.json").read_text(encoding="utf-8"))

    def test_correct_add_prune_and_merge(self):
        result = self.refine()
        self.assertEqual(result["images"][0], self.gt["images"][0])
        self.assertEqual(result["annotations"][0], self.gt["annotations"][0])
        self.assertEqual(result["categories"], self.gt["categories"])
        self.assertEqual(len(result["images"]), 2)
        self.assertEqual(result["images"][1], dict(id=9, file_name="synth/synthetic.jpg"))
        annotations = result["annotations"][1:]
        self.assertEqual(
            sorted((a["bbox"][0], a["category_id"]) for a in annotations),
            [(0, 1), (34, 0), (95, 0), (140, 1)],
        )
        self.assertEqual({a["image_id"] for a in annotations}, {9})
        self.assertEqual({a["id"] for a in annotations}, {13, 14, 15, 16})

    def test_synthetic_only(self):
        data = self.refine(extra=["--synthetic-only"])
        self.assertEqual(len(data["images"]), 1)
        self.assertEqual(len(data["annotations"]), 4)
        self.assertEqual(data["images"][0]["file_name"], "synth/synthetic.jpg")
        self.assertEqual(data["categories"], self.gt["categories"])

    def test_legacy_output_flag(self):
        self.assertEqual(self.refine("--output"), self.refine("--out_json"))

    def test_sparse_category_ids(self):
        for data in (self.gt, self.layout):
            for cat in data["categories"]:
                cat["id"] = [3, 11][cat["id"]]
        for row in self.gt["annotations"] + self.layout["annotations"] + self.pred:
            row["category_id"] = [3, 11][row["category_id"]]
        result = self.refine()
        self.assertEqual(
            sorted(a["category_id"] for a in result["annotations"][1:]), [3, 3, 11, 11]
        )

    def test_no_detections_keeps_real_set(self):
        self.pred = []
        self.assertEqual(self.refine(), self.gt)

    def test_class_with_one_detection(self):
        self.pred = [box(140, 1, score=0.9)]
        result = self.refine()
        self.assertEqual(len(result["annotations"]), 2)
        self.assertEqual(result["annotations"][1]["bbox"], [140, 0, 10, 10])

    def test_refuse_input_overwrite(self):
        for name, data in [("gt", self.gt), ("ge", self.layout), ("det", self.pred)]:
            (self.root / (name + ".json")).write_text(json.dumps(data), encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--GT_json",
                "gt.json",
                "--GE_json",
                "ge.json",
                "--DET_json",
                "det.json",
                "--out_json",
                "gt.json",
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=40,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Output must be different", proc.stderr)
        self.assertEqual(json.loads((self.root / "gt.json").read_text()), self.gt)

    def test_corrected_box_area(self):
        self.pred[1]["bbox"] = [34, 0, 11, 10]
        result = self.refine()
        corrected = next(a for a in result["annotations"] if a["bbox"][0] == 34)
        self.assertEqual(corrected["area"], 110)


if __name__ == "__main__":
    unittest.main()

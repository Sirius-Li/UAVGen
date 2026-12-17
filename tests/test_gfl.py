import ast
import tempfile
import unittest
from pathlib import Path

from uavgen.coco import write
from uavgen.gfl import make_config


class TestGFL(unittest.TestCase):
    def test_categories_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cats = [dict(name="car", id=8), dict(name="bus", id=2)]
            write(d / "train.json", dict(categories=cats))
            write(d / "val.json", dict(categories=cats))
            (d / "base.py").touch()
            output = d / "experiment.py"
            args = (d / "base.py", d / "train.json", d / "val.json", d, d, output)
            make_config(*args)
            tree = ast.parse(output.read_text(encoding="utf-8"))
            cfg = {a.targets[0].id: ast.literal_eval(a.value) for a in tree.body}
            self.assertEqual(cfg["model"]["bbox_head"]["num_classes"], 2)
            self.assertEqual(
                cfg["train_dataloader"]["dataset"]["metainfo"]["classes"], ("car", "bus")
            )
            self.assertEqual(
                cfg["test_evaluator"]["ann_file"], (d / "val.json").resolve().as_posix()
            )
            write(d / "wrong.json", dict(categories=cats[::-1]))
            with self.assertRaisesRegex(ValueError, "same names and order"):
                make_config(d / "base.py", d / "train.json", d / "wrong.json", d, d, d / "bad.py")

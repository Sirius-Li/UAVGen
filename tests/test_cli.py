"""Offline integration test with a miniature FLUX pipeline and two synthetic images."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from diffusers import FluxPipeline
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTokenizer,
    T5Config,
    T5EncoderModel,
    T5TokenizerFast,
)

from tests.test_data import fixture
from tests.test_flow import tiny
from tools.flux_uav.annotation_utils import label_postprocess_clsWise as labels
from uavgen import cli
from uavgen.coco import read, write
from uavgen.prototypes import extract, select
from uavgen.regions import crop, merge


def miniature(root):
    modules, *_ = tiny()
    (root / "vocab.json").write_text(json.dumps({"<|startoftext|>": 0, "<|endoftext|>": 1}))
    (root / "merges.txt").write_text("#version: 0.2\n")
    clip = CLIPTokenizer(
        vocab_file=str(root / "vocab.json"),
        merges_file=str(root / "merges.txt"),
        model_max_length=77,
    )
    text_encoder = CLIPTextModel(
        CLIPTextConfig(
            vocab_size=2,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            max_position_embeddings=77,
            eos_token_id=1,
            bos_token_id=0,
            pad_token_id=1,
        )
    )
    tokenizer = Tokenizer(models.WordLevel({"<pad>": 0, "<unk>": 1, "</s>": 2}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    t5 = T5TokenizerFast(tokenizer_object=tokenizer, extra_ids=0, model_max_length=512)
    t5_encoder = T5EncoderModel(
        T5Config(vocab_size=len(t5), d_model=32, d_kv=8, d_ff=32, num_layers=1, num_heads=2)
    )
    pipe = FluxPipeline(
        vae=modules.vae,
        transformer=modules.transformer,
        scheduler=modules.scheduler,
        text_encoder=text_encoder,
        tokenizer=clip,
        text_encoder_2=t5_encoder,
        tokenizer_2=t5,
    )
    pipe.save_pretrained(root / "base")
    return modules.vae


class TestCLI(unittest.TestCase):
    @patch("torch.cuda.is_available", return_value=False)
    def test_offline_pipeline(self, _cuda):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fixture(d)
            vae = miniature(d)
            extract(d / "gt.json", d / "pred.json", d / "input", d / "patches", quantile=0.4)
            select(d / "patches", d / "bank", vae)
            crop(d / "gt.json", d / "input", d / "crops", [32])
            common = [
                "--model",
                str(d / "base"),
                "--precision",
                "fp32",
                "--steps",
                "1",
                "--annotations",
                str(d / "crops/train.json"),
                "--images",
                str(d / "crops/images"),
                "--prototypes",
                str(d / "bank"),
            ]
            with patch.object(
                sys,
                "argv",
                ["cli", "train", *common, "--output", str(d / "run"), "--accumulate", "1"],
            ):
                cli.main()
            with patch.object(
                sys,
                "argv",
                [
                    "cli",
                    "generate",
                    *common,
                    "--output",
                    str(d / "generated"),
                    "--checkpoint",
                    str(d / "run/final"),
                ],
            ):
                cli.main()
            merged = merge(d / "crops/train.json", d / "generated/images", d / "merged", spacing=4)
            # Supply synthetic detector outputs in the merged coordinate system.
            write(
                d / "det.json",
                [
                    dict(
                        image_id=a["image_id"],
                        category_id=a["category_id"],
                        bbox=a["bbox"],
                        score=0.85,
                    )
                    for a in merged["annotations"]
                ],
            )
            with patch.object(
                sys,
                "argv",
                [
                    "refine",
                    "--GT_json",
                    str(d / "gt.json"),
                    "--GE_json",
                    str(d / "merged/layouts.json"),
                    "--DET_json",
                    str(d / "det.json"),
                    "--img_relative_path",
                    "merged/images",
                    "--out_json",
                    "combined.json",
                ],
            ):
                labels.main()
            combined = read(d / "combined.json")
            self.assertEqual(len(combined["images"]), 3)
            self.assertEqual(len(combined["annotations"]), 12)
            self.assertTrue((d / combined["images"][-1]["file_name"]).is_file())

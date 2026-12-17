"""Generate a local MMDetection GFL configuration for a COCO training split."""

import argparse
from pathlib import Path
from pprint import pformat

from .coco import read


def class_order(annotations):
    # MMDetection's contiguous labels follow the order of the COCO categories.
    categories = read(annotations)["categories"]
    names = tuple(c["name"] for c in categories)
    if (
        not names
        or len(set(names)) != len(names)
        or len({c["id"] for c in categories}) != len(names)
    ):
        raise ValueError("Expected distinct class names and IDs")
    return names


def make_config(base, train, val, images, val_images, output):
    if output.suffix != ".py" or not base.is_file():
        raise ValueError("Specify the upstream GFL .py config and a new .py output file")
    names = class_order(train)
    if class_order(val) != names:
        raise ValueError("Training and validation classes must have the same names and order")

    def loader(ann, folder):
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        return dict(
            batch_size=1,
            num_workers=2,
            dataset=dict(
                type="CocoDataset",
                data_root="",
                ann_file=ann.resolve().as_posix(),
                data_prefix=dict(img=folder.resolve().as_posix()),
                metainfo=dict(classes=names),
            ),
        )

    val_loader = loader(val, val_images)
    evaluator = dict(ann_file=val.resolve().as_posix(), classwise=True)
    config = dict(
        _base_=base.resolve().as_posix(),
        model=dict(
            bbox_head=dict(num_classes=len(names)),
            test_cfg=dict(
                nms_pre=3000,
                score_thr=0.05,
                nms=dict(type="nms", iou_threshold=0.5),
                max_per_img=3000,
            ),
        ),
        train_dataloader=loader(train, images),
        val_dataloader=val_loader,
        test_dataloader=val_loader,
        val_evaluator=evaluator,
        test_evaluator=evaluator,
        optim_wrapper=dict(optimizer=dict(lr=0.005, momentum=0.9, weight_decay=0.0001)),
        auto_scale_lr=dict(enable=False, base_batch_size=2),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as fp:
        for key, value in config.items():
            fp.write(f"{key} = {pformat(value, sort_dicts=False)}\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "train", "val", "images", "val-images", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    make_config(**vars(p.parse_args()))


if __name__ == "__main__":
    main()

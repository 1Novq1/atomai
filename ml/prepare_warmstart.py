"""Preserve the COCO YOLO11 classifier for apple, banana and orange."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import CANONICAL_CLASSES, COCO_CLASS_MAP

NAMES = dict(enumerate(CANONICAL_CLASSES))
COCO_ROWS = {CANONICAL_CLASSES.index(name): source for source, name in COCO_CLASS_MAP.items()}


def adapt_classifier(model, seed=42):
    import torch
    from torch import nn
    from ultralytics.nn.modules.head import Detect

    head = model.model[-1]
    if (type(head) is not Detect or getattr(head, "end2end", False) or head.nc != 80
            or any(model.names[source] != NAMES[target] for target, source in COCO_ROWS.items())):
        raise ValueError("Expected a standard COCO YOLO11 detection checkpoint")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for branch in head.cv3:
            original = branch[-1]
            if not isinstance(original, nn.Conv2d) or original.out_channels != 80 or original.kernel_size != (1, 1):
                raise ValueError("Unexpected YOLO11 classification layer")
            adapted = nn.Conv2d(original.in_channels, len(NAMES), 1)
            for target, source in COCO_ROWS.items():
                adapted.weight[target].copy_(original.weight[source])
                adapted.bias[target].copy_(original.bias[source])
            apple = COCO_ROWS[0]
            noise = torch.randn(original.weight[apple].shape, generator=generator) * 0.01
            adapted.weight[2].copy_(original.weight[apple] + noise)
            adapted.bias[2].copy_(original.bias[list(COCO_ROWS.values())].mean())
            branch[-1] = adapted
    head.nc = len(NAMES)
    head.no = head.nc + head.reg_max * 4
    model.nc = model.yaml["nc"] = head.nc
    model.names = NAMES.copy()
    return model


def prepare(source, output, seed):
    import torch
    from ultralytics import YOLO

    if output.exists():
        raise FileExistsError(output)
    yolo = YOLO(str(source))
    model = adapt_classifier(yolo.model.cpu().float(), seed).eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Full FP32 keeps copied rows exact. Avoid carrying the COCO optimizer or EMA.
    temporary = output.with_suffix(".tmp")
    try:
        torch.save({"model": model, "train_args": {"task": "detect"}}, temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", choices=("n", "s", "m"), default=("n", "s", "m"))
    parser.add_argument("--source-dir", type=Path, default=Path("weights"))
    parser.add_argument("--output-dir", type=Path, default=Path("weights"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for size in args.sizes:
        output = args.output_dir / f"warmstart_{size}_4cls.pt"
        prepare(args.source_dir / f"yolo11{size}.pt", output, args.seed)
        print(output)


if __name__ == "__main__":
    main()

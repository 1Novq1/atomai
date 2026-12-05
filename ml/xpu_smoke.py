"""Check one training epoch on Intel Arc using a disposable generated fixture."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import CANONICAL_CLASSES
from ml.train import AUGMENTATIONS, STAGE_A, checked_loss_rows, checkpoint_trainer, xpu_cpu_label_packing


def make_fixture(folder):
    import yaml
    from PIL import Image, ImageDraw

    rng = random.Random(42)
    colors = ("red", "yellow", "green", "orange")
    for split, count in (("train", 16), ("val", 4)):
        images, labels = folder / "images" / split, folder / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for index in range(count):
            image = Image.new("RGB", (640, 640), tuple(rng.randrange(50, 190) for _ in range(3)))
            draw = ImageDraw.Draw(image)
            rows = []
            for cls, color in enumerate(colors):
                x = cls % 2 * 320 + rng.randrange(30, 150)
                y = cls // 2 * 320 + rng.randrange(30, 150)
                width, height = rng.randrange(60, 160), rng.randrange(60, 160)
                draw.ellipse((x, y, x + width, y + height), fill=color)
                rows.append(f"{cls} {(x+width/2)/640} {(y+height/2)/640} {width/640} {height/640}\n")
            image.save(images / f"{index:02d}.jpg")
            (labels / f"{index:02d}.txt").write_text("".join(rows), encoding="utf-8")
    config = {"path": str(folder), "train": "images/train", "val": "images/val",
              "names": dict(enumerate(CANONICAL_CLASSES))}
    data = folder / "data.yaml"
    data.write_text(yaml.safe_dump(config), encoding="utf-8")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--xpu-labels-on-cpu", action="store_true")
    args = parser.parse_args()
    import torch
    import ultralytics

    devices = {f"xpu:{i}": torch.xpu.get_device_name(i) for i in range(torch.xpu.device_count())}
    device = next((key for key, name in devices.items() if "A770" in name.upper()), None)
    if device is None:
        raise RuntimeError(f"Intel Arc A770 is not available to PyTorch: {devices}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    data = make_fixture(output / "synthetic_fixture")
    model = ultralytics.YOLO(str(args.weights.resolve()))

    def record_device(trainer):
        actual = str(next(trainer.model.parameters()).device)
        if actual != device:
            raise RuntimeError(f"Trainer used {actual}, expected {device}")
        state = dict(device=actual, gpu=devices[device], requested_amp=args.amp, actual_amp=bool(trainer.amp),
                     cpu_label_packing=args.xpu_labels_on_cpu,
                     torch=torch.__version__, ultralytics=ultralytics.__version__)
        (output / "training_device.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(json.dumps(state), flush=True)

    model.add_callback("on_train_start", record_device)
    options = AUGMENTATIONS | STAGE_A | dict(epochs=1, erasing=0.2, scale=0.5)
    with xpu_cpu_label_packing(args.xpu_labels_on_cpu):
        model.train(trainer=checkpoint_trainer(), data=str(data), imgsz=640, batch=16, workers=args.workers,
                    seed=42, device=device, amp=args.amp, project=str(output), name="diagnostic", plots=False, **options)
    checked_loss_rows(output / "diagnostic" / "results.csv")
    print("One epoch completed with finite losses. Synthetic diagnostics only.", flush=True)


if __name__ == "__main__":
    main()

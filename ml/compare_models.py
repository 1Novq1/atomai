"""Compare evaluated YOLO11 checkpoints on the same own validation split."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import CANONICAL_CLASSES


def read_pair(folder):
    def report(device):
        return json.loads((folder / device / "metrics.json").read_text(encoding="utf-8"))

    xpu, cpu = report("xpu"), report("cpu")
    if (xpu.get("split") != "own_holdout" or cpu.get("split") != "own_holdout"
            or xpu["conf"] != cpu["conf"] or xpu["weights_sha256"] != cpu["weights_sha256"]
            or xpu["holdout_sha256"] != cpu["holdout_sha256"]
            or not xpu["inference"]["device"].startswith("xpu:") or cpu["inference"]["device"] != "cpu"):
        raise ValueError(f"Incompatible CPU and XPU reports in {folder}")
    xpu_config = {key: value for key, value in xpu["inference"].items() if key != "device"}
    cpu_config = {key: value for key, value in cpu["inference"].items() if key != "device"}
    if xpu_config != cpu_config:
        raise ValueError(f"CPU and XPU preprocessing or thresholds differ in {folder}")
    return xpu, cpu


def ranking(pair):
    xpu, cpu = pair
    pear = xpu["per_class"]["pear"]
    return (round(xpu["macro_f1"], 2), -round(xpu["mae_per_image_class"], 2),
            -xpu["empty_images_with_detections"], round(pear["recall"], 2), round(pear["precision"], 2),
            -cpu["mean_inference_ms"])


def compare(input_dir, sizes=("n", "s", "m")):
    pairs = {f"yolo11{size}": read_pair(input_dir / f"yolo11{size}") for size in sizes}
    if len({xpu["holdout_sha256"] for xpu, _ in pairs.values()}) != 1:
        raise ValueError("Model reports must use the same images and ground truth")
    winner = max(pairs, key=lambda name: ranking(pairs[name]))
    lines = [f"Selected model: **{winner}**", "",
             "| Model | Conf | mAP50 | mAP50:95 | Macro F1 | MAE / image / class | Empty frames with FP | XPU ms | CPU ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, (xpu, cpu) in pairs.items():
        metrics = [f"{xpu[key]:.4f}" for key in ("conf", "mAP50", "mAP50:95", "macro_f1", "mae_per_image_class")]
        metrics += [f"{xpu['empty_images_with_detections']}/{xpu['empty_images']}",
                    f"{xpu['mean_inference_ms']:.2f}", f"{cpu['mean_inference_ms']:.2f}"]
        lines.append("| " + " | ".join([name, *metrics]) + " |")
    lines += ["", "| Model | Class | Precision | Recall | F1 |", "|---|---|---:|---:|---:|"]
    for name, (xpu, _) in pairs.items():
        for label in CANONICAL_CLASSES:
            row = [f"{xpu['per_class'][label][key]:.4f}" for key in ("precision", "recall", "f1")]
            lines.append("| " + " | ".join([name, label, *row]) + " |")
    xpu, cpu = pairs[winner]
    lines += ["", "Timings use batch size 1 and the low AP threshold on both devices.", "", "```json",
              json.dumps({"xpu": xpu["hardware"], "cpu": cpu["hardware"]}, indent=2), "```", ""]
    return winner, "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Reports at yolo11{n,s,m}/{cpu,xpu}/metrics.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, report = compare(args.input_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(report)
    print(report)


if __name__ == "__main__":
    main()

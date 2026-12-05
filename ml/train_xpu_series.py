"""Train selected YOLO11 sizes after the own dataset passes audit."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.compare_models import compare
from ml.train import audited_data
from ml.common import sha256

ROOT = Path(__file__).resolve().parents[1]


def completed_stage_a(run_dir, name):
    weights = run_dir/'training'/f'{name}_a'/'weights'/'best.pt'
    baseline = json.loads((run_dir/'warmstart_eval'/name/'metrics.json').read_text(encoding='utf-8'))
    evaluated = json.loads((run_dir/'stage_a_eval'/name/'metrics.json').read_text(encoding='utf-8'))
    if (baseline.get('split') != 'own_holdout' or evaluated.get('split') != 'own_holdout'
            or baseline['holdout_sha256'] != evaluated['holdout_sha256']
            or baseline['conf'] != evaluated['conf'] or evaluated['weights_sha256'] != sha256(weights)):
        raise ValueError('Completed stage A weights and evaluation do not match')
    return weights, baseline, evaluated


def run(script, log, *options):
    command = [sys.executable, "-u", str(ROOT / "ml" / script), *map(str, options)]
    with log.open("x", encoding="utf-8") as stream:
        print(subprocess.list2cmdline(command), file=stream, flush=True)
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def evaluation(run_dir, data_root, weights, folder, device, conf=None):
    options = ("--sweep",) if conf is None else ("--conf", conf)
    log = run_dir / "logs" / ("_".join(folder.relative_to(run_dir).parts) + ".log")
    run("evaluate.py", log, "--weights", weights,
        "--images-dir", data_root / "images" / "val", "--labels-dir", data_root / "labels" / "val",
        "--device", device, "--output-dir", folder, *options)
    return json.loads((folder / "metrics.json").read_text(encoding="utf-8"))


def stage(run_dir, config, name, weights, phase, device, amp, size, short_medium, label_options, deadline=None):
    length = ("--epochs", 35, "--patience", 12) if phase == "b" and size == "m" and short_medium else ()
    stop = ("--deadline-utc", deadline) if phase == 'b' and deadline else ()
    run("train.py", run_dir / "logs" / f"train_{name}.log", "--data", config, "--model", weights,
        "--name", name, "--stage", phase, "--device", device, "--output-dir", run_dir / "training", amp, *length,
        *label_options, *stop)
    return run_dir / "training" / name / "weights" / "best.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--warmstarts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--precision", choices=("auto", "fp32"), default="auto")
    parser.add_argument("--sizes", nargs="+", choices=("n", "s", "m"), default=["n", "s", "m"])
    parser.add_argument("--short-medium", action="store_true")
    parser.add_argument("--xpu-labels-on-cpu", action="store_true")
    parser.add_argument("--max-legacy-f1-drop", type=float, default=0.05)
    parser.add_argument("--resume-after-a", action="store_true", help="Reuse completed Medium stage A and its evaluation; stage B must not exist")
    parser.add_argument("--deadline-utc", help="Stop stage B before this timezone-aware ISO timestamp")
    args = parser.parse_args()
    config = args.data.resolve()
    data_root, _, _ = audited_data(config)
    if not args.device.startswith("xpu:") or not 0 <= args.max_legacy_f1_drop <= 1:
        parser.error("Use xpu:<index> and a maximum F1 drop between 0 and 1")
    import torch
    index = int(args.device.split(":")[1])
    if index not in range(torch.xpu.device_count()) or "A770" not in torch.xpu.get_device_name(index).upper():
        raise ValueError(f"{args.device} is not an available Arc A770")
    output = args.output.resolve()
    if args.resume_after_a and (args.sizes != ['m'] or args.precision != 'fp32'):
        parser.error('Resume after A requires --sizes m --precision fp32')
    (output / "logs").mkdir(parents=True, exist_ok=args.resume_after_a)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(output / "ultralytics"))
    sizes = tuple(dict.fromkeys(args.sizes))
    warmstarts = {size: args.warmstarts.resolve() / f"warmstart_{size}_4cls.pt" for size in sizes}
    for path in warmstarts.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    label_options = ("--xpu-labels-on-cpu",) if args.xpu_labels_on_cpu else ()
    smoke_size = sizes[0]
    smoke = None
    if args.resume_after_a:
        if (output/'training'/'yolo11m_b').exists():
            raise FileExistsError('Preserve the interrupted stage B directory before resuming')
        smoke = output/'training'/'yolo11m_a'/'weights'/'best.pt'
        if not smoke.is_file():
            raise FileNotFoundError(smoke)
    elif args.precision == "auto":
        try:
            smoke = stage(output, config, f"smoke_{smoke_size}_amp", warmstarts[smoke_size], "smoke", args.device, "--amp", smoke_size, False, label_options)
        except subprocess.CalledProcessError:
            print("AMP smoke test failed, retrying in FP32", flush=True)
    if smoke is None:
        smoke = stage(output, config, f"smoke_{smoke_size}_fp32", warmstarts[smoke_size], "smoke", args.device, "--no-amp", smoke_size, False, label_options)
    amp_json = smoke.parents[1] / "precision.json"
    amp = "--amp" if json.loads(amp_json.read_text(encoding="utf-8"))["actual_amp"] else "--no-amp"

    rejected = {}
    for size, initial in warmstarts.items():
        name = f"yolo11{size}"
        if args.resume_after_a:
            stage_a, baseline, a = completed_stage_a(output, name)
        else:
            stage_a = stage(output, config, f"{name}_a", initial, "a", args.device, amp, size, False, label_options)
            baseline = evaluation(output, data_root, initial, output / "warmstart_eval" / name, args.device)
            a = evaluation(output, data_root, stage_a, output / "stage_a_eval" / name, args.device, baseline["conf"])
        legacy = ("apple", "banana", "orange")
        drop = sum(baseline["per_class"][label]["f1"] - a["per_class"][label]["f1"] for label in legacy) / len(legacy)
        if drop > args.max_legacy_f1_drop:
            rejected[name] = drop
            print(f"{name} stage A lowered mean COCO fruit F1 by {drop:.3f}; inspect logged reports", flush=True)
            continue
        best = stage(output, config, f"{name}_b", stage_a, "b", args.device, amp, size, args.short_medium, label_options, args.deadline_utc)
        xpu = evaluation(output, data_root, best, output / "eval" / name / "xpu", args.device)
        evaluation(output, data_root, best, output / "eval" / name / "cpu", "cpu", xpu["conf"])

    if rejected:
        (output / "stage_a_rejections.json").write_text(json.dumps(rejected, indent=2), encoding="utf-8")
        raise ValueError("Stage A was rejected for some requested sizes. Inspect stage_a_rejections.json")
    winner, report = compare(output / "eval", sizes)
    (output / "comparison.md").write_text(report, encoding="utf-8")
    artifacts = output / "winner" / "ml" / "artifacts"
    weights = output / "winner" / "weights"
    artifacts.mkdir(parents=True)
    weights.mkdir()
    training = output / "training" / f"{winner}_b"
    evaluation_dir = output / "eval" / winner / "cpu"
    for name in ("args.yaml", "results.csv", "precision.json", "train_summary.json"):
        shutil.copy2(training / name, artifacts / name)
    shutil.copy2(output / "logs" / f"train_{winner}_b.log", artifacts / "train.log")
    shutil.copy2(training / "weights" / "best.pt", weights / "best.pt")
    for extension in ("json", "md"):
        shutil.copy2(evaluation_dir / f"metrics.{extension}", artifacts / f"metrics_own_val.{extension}")
    shutil.copytree(evaluation_dir / "errors", artifacts / "errors")
    config_dir = output / "winner" / "app"
    config_dir.mkdir()
    metrics = json.loads((evaluation_dir / "metrics.json").read_text(encoding="utf-8"))
    (config_dir / "inference_defaults.json").write_text(json.dumps({"conf": metrics["conf"]}, indent=2) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

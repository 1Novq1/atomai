"""Train on audited own data; retain weights, settings, CSV log and summary."""
import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from contextlib import contextmanager
from copy import copy, deepcopy
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ml.common import hardware, sha256, write_json
from ml.validate_dataset import validate_dataset
from app.config import CANONICAL_CLASSES

AUGMENTATIONS = dict(hsv_h=.01,hsv_s=.5,hsv_v=.4,mosaic=1.0,close_mosaic=10,fliplr=.5,flipud=0.0)
STAGE_A = dict(epochs=10, freeze=10, optimizer="AdamW", lr0=0.002, lrf=0.1, warmup_epochs=2, close_mosaic=0)
STAGE_B = dict(epochs=45, patience=15, freeze=0, optimizer="AdamW", lr0=0.0008, lrf=0.05,
               cos_lr=True, warmup_epochs=2, close_mosaic=10)


def deadline_callback(deadline_utc, clock=None):
    deadline = datetime.fromisoformat(deadline_utc.replace('Z', '+00:00'))
    if deadline.tzinfo is None:
        raise ValueError('Training deadline must include a timezone')
    clock = clock or (lambda: datetime.now(timezone.utc))
    # Reserve one minute for validation, saving and final checkpoint cleanup.
    cutoff = deadline.timestamp() - 60

    def stop_at_deadline(trainer):
        if clock().timestamp() >= cutoff:
            if not getattr(trainer, 'fruit_deadline_reached', False):
                print('Training deadline reached; finalizing the best checkpoint', flush=True)
            trainer.fruit_deadline_reached = True
            trainer.stop = True

    return stop_at_deadline


def checkpoint_trainer():
    from ultralytics.models.yolo.detect import DetectionTrainer

    class CheckpointTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if weights is None or weights.names != dict(enumerate(CANONICAL_CLASSES)):
                raise ValueError("Staged training requires a four-class warmstart or stage A checkpoint")
            if self.data["nc"] != len(CANONICAL_CLASSES) or self.data["channels"] != 3:
                raise ValueError("Warmstart requires four classes and RGB input")
            # Building from an nc=4 YAML shrinks the hidden cv3 channels in YOLO11n.
            model = deepcopy(weights).float()
            print(f"Transferred {len(model.state_dict())}/{len(weights.state_dict())} items from checkpoint")
            return model

    return CheckpointTrainer


@contextmanager
def xpu_cpu_label_packing(enabled):
    """Work around a Level Zero failure in unique() on small integer label tensors."""
    if not enabled:
        yield
        return
    import torch
    from ultralytics.utils.loss import v8DetectionLoss

    original = v8DetectionLoss.preprocess

    def preprocess(loss, targets, batch_size, scale_tensor):
        if targets.device.type != "xpu":
            return original(loss, targets, batch_size, scale_tensor)
        cpu_loss = copy(loss)
        cpu_loss.device = torch.device("cpu")
        return original(cpu_loss, targets.cpu(), batch_size, scale_tensor.cpu()).to(targets.device)

    v8DetectionLoss.preprocess = preprocess
    try:
        yield
    finally:
        v8DetectionLoss.preprocess = original


def checked_loss_rows(path):
    columns = ("train/box_loss", "train/cls_loss", "train/dfl_loss")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [{key.strip(): value for key, value in row.items()} for row in csv.DictReader(stream)]
    if not rows or any(not math.isfinite(float(row[column])) for row in rows for column in columns):
        raise ValueError(f"No epochs or nonfinite training loss in {path}")
    return len(rows)


def audited_data(config):
    import yaml

    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    if data["names"] != dict(enumerate(CANONICAL_CLASSES)):
        raise ValueError("Dataset class names/order must be 0..3 apple,banana,pear,orange")
    root = (config.resolve().parent / data["path"]).resolve()
    if data.get("train") != "images/train" or data.get("val") != "images/val":
        raise ValueError("Use images/train and images/val so the audited splits match training")
    report = validate_dataset(root)
    if not report["pass"]:
        raise ValueError("Dataset audit failed; run ml/validate_dataset.py and resolve quotas/leaks/provenance")
    return root, data, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("ml/configs/data.yaml"))
    p.add_argument("--model",default="yolo11n.pt")
    p.add_argument("--stage", choices=("smoke", "a", "b"))
    p.add_argument("--epochs",type=int)
    p.add_argument("--patience",type=int)
    p.add_argument("--imgsz",type=int,default=640)
    p.add_argument("--batch",type=int)
    p.add_argument("--name",default="fruitlens")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device")
    p.add_argument("--workers", type=int)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--xpu-labels-on-cpu", action="store_true", help="Work around XPU unique() label-packing errors")
    p.add_argument("--deadline-utc", help="Timezone-aware ISO deadline; stop between batches, reserving 60s for finalization (Ultralytics 8.4+)")
    p.add_argument("--output-dir",type=Path,default=Path("runs/train"))
    args = p.parse_args()
    stop_callback = deadline_callback(args.deadline_utc) if args.deadline_utc else None
    stage = (STAGE_B if args.stage == "b" else STAGE_A if args.stage else {}).copy()
    schedule = args.output_dir.resolve().parent / "schedule.json"
    if args.stage and schedule.is_file():
        overrides = json.loads(schedule.read_text(encoding="utf-8-sig")).get(args.name, {})
        if (not isinstance(overrides, dict) or overrides.keys() - {"epochs", "patience"}
                or any(type(value) is not int or value < 1 for value in overrides.values())):
            p.error("Schedule overrides must contain positive integer epochs/patience")
        stage.update(overrides)
        if overrides:
            print(f"Stage schedule from {schedule}: {overrides}", flush=True)
    default_epochs = 1 if args.stage == "smoke" else stage.get("epochs", 100)
    args.epochs = args.epochs if args.epochs is not None else default_epochs
    args.batch = args.batch if args.batch is not None else (16 if args.stage else 8)
    args.device = args.device or ("xpu:0" if args.stage else "cpu")
    if args.device == "xpu":
        args.device = "xpu:0"
    if min(args.epochs,args.imgsz,args.batch) < 1 or Path(args.name).name != args.name:
        p.error("epochs/imgsz/batch must be positive; name must be a directory name")
    if args.stage == "smoke" and args.epochs != 1:
        p.error("The smoke stage runs exactly one epoch")
    import yaml
    root, data, report = audited_data(args.data)
    folder = args.output_dir.resolve()/args.name
    folder.mkdir(parents=True,exist_ok=False)
    data["path"] = str(root)
    resolved = folder/"data.resolved.yaml"
    resolved.write_text(yaml.safe_dump(data,sort_keys=False),encoding="utf-8")
    write_json(folder/"dataset_validation.json",report)
    from ultralytics import YOLO
    model = YOLO(args.model)
    if stop_callback:
        model.add_callback('on_train_batch_end', stop_callback)
        model.add_callback('on_fit_epoch_end', stop_callback)
        print(f'Training deadline: {args.deadline_utc}; checkpoint finalization reserve: 60s', flush=True)
    options = AUGMENTATIONS | stage
    options["epochs"] = args.epochs
    if args.stage:
        options.update(erasing=0.2, scale=0.5, workers=4, amp=True)
    if args.workers is not None:
        options["workers"] = args.workers
    if args.amp is not None:
        options["amp"] = args.amp
    if args.patience is not None:
        options["patience"] = args.patience
    if args.stage:
        def record_precision(trainer):
            device = str(next(trainer.model.parameters()).device)
            if args.device.startswith("xpu:") and device != args.device:
                raise RuntimeError(f"Trainer used {device}, expected {args.device}")
            write_json(folder / "precision.json", {"device": device, "requested_amp": options["amp"],
                                                   "actual_amp": bool(trainer.amp),
                                                   "cpu_label_packing": args.xpu_labels_on_cpu})

        model.add_callback("on_train_start", record_precision)
    with xpu_cpu_label_packing(args.xpu_labels_on_cpu):
        model.train(trainer=checkpoint_trainer() if args.stage else None,
                    data=str(resolved),imgsz=args.imgsz,batch=args.batch,seed=args.seed,
                    deterministic=True,device=args.device,project=str(folder.parent),name=args.name,exist_ok=True,
                    **options)
    best = folder/"weights/best.pt"
    for artifact in (best,folder/"args.yaml",folder/"results.csv"):
        if not artifact.is_file():
            raise FileNotFoundError(f"Training artifact missing: {artifact}")
    epochs_completed = checked_loss_rows(folder/"results.csv")
    write_json(folder/"train_summary.json",dict(initial_model=args.model,best_weights=str(best),
               best_sha256=sha256(best),arguments=vars(args)|{"data":str(args.data),"output_dir":str(args.output_dir)},
               training_options=options,epochs_completed=epochs_completed,
               deadline_reached=bool(getattr(model.trainer, 'fruit_deadline_reached', False)),hardware=hardware()))
    print(f"Training complete: {best}. Explicitly copy this chosen checkpoint to weights/best.pt after own-holdout evaluation.")


if __name__ == "__main__":
    main()

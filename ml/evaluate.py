"""Independent AP and fixed operating point metrics on the OWN holdout only."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from dataclasses import replace
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import AP_CONF, DEFAULT_CONF, IOU_THRESHOLD, Settings
from ml.common import (hardware, images_in, inference_config, make_detector, predict_images,
                       probability, read_image, read_labels, sha256, write_json)
from ml.metrics import compute_metrics, match


def markdown(metrics):
    lines = ["| Class | Precision | Recall | F1 | AP50 |", "|---|---:|---:|---:|---:|"]
    for name, values in metrics["per_class"].items():
        lines.append("| " + name + " | " + " | ".join("N/A" if values[k] is None else f"{values[k]:.6f}" for k in ("precision","recall","f1","ap50")) + " |")
    lines += ["", "| Metric | Value |", "|---|---:|"]
    for k in ("mAP50","mAP50:95","macro_f1","mae_per_image_class","mae_total_per_image","conf","matching_iou","images","mean_inference_ms"):
        lines.append(f"| {k} | {metrics.get(k)} |")
    lines += ["", "MAE image/class = sum(|pred[i,c]-GT[i,c]|)/(N*4).",
              "MAE total = sum(|sum_c pred[i,c]-sum_c GT[i,c]|)/N.",
              "AP: conf >= 0.001, 101 recall points, IoU=.50:.05:.95, maxDets=100 per image/category; no crowd/ignore.",
              "AP omits categories without GT; Macro F1 averages all four classes.",
              "Timing includes RGB/letterbox inference and NMS, excludes file loading/model load/warmup.",
              "", "Hardware and inference configuration:", "```json", json.dumps(metrics.get("hardware",{}),indent=2),
              json.dumps(metrics.get("inference",{}),indent=2), "```"]
    return "\n".join(lines)+"\n"


def save_errors(root, gt, pred, conf, output, limit=10):
    from PIL import ImageDraw
    output.mkdir(parents=True,exist_ok=True)
    saved = 0
    for image, boxes in gt.items():
        selected = [p for p in pred[image] if p["confidence"] >= conf]
        mismatch = False
        for cls in range(4):
            g, p = [b for b in boxes if b["class_id"]==cls], [b for b in selected if b["class_id"]==cls]
            tp = sum(flag for _,flag in match(g,p,IOU_THRESHOLD))
            mismatch |= tp != len(g) or tp != len(p)
        if not mismatch:
            continue
        canvas = read_image(root/image)
        draw = ImageDraw.Draw(canvas)
        for group, color, prefix in ((boxes,"green","GT"),(selected,"red","Pred")):
            for b in group:
                draw.rectangle(b["bbox"],outline=color,width=2)
                draw.text(tuple(b["bbox"][:2]),f"{prefix}:{b['class_id']}",fill=color)
        canvas.save(output/f"{saved:02d}_{Path(image).stem}.jpg")
        saved += 1
        if saved == limit:
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",required=True,type=Path)
    p.add_argument("--images-dir",required=True,type=Path)
    p.add_argument("--labels-dir",required=True,type=Path)
    p.add_argument("--manifest",type=Path,help="Provenance CSV; defaults to dataset root/provenance.csv; evaluate eligible own val only")
    p.add_argument("--conf",type=probability,default=DEFAULT_CONF)
    p.add_argument("--iou",type=float,choices=[IOU_THRESHOLD],default=IOU_THRESHOLD)
    p.add_argument("--sweep",action="store_true",help="Own holdout only: conf .15:.05:.70; maximize Macro F1 then minimize class MAE")
    p.add_argument("--device", help="Inference device, for example cpu or xpu:0")
    p.add_argument("--output-dir",type=Path,default=Path("runs/evaluate"))
    args = p.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Output directory is not empty; use a fresh directory to preserve earlier reports")
    paths = images_in(args.images_dir)
    manifest = args.manifest or args.images_dir.resolve().parents[1]/"provenance.csv"
    dataset_root = manifest.resolve().parent
    with manifest.open(encoding="utf-8-sig",newline="") as stream:
        rows = {r["image"].replace("\\","/"):r for r in csv.DictReader(stream)}
    selected = []
    for path in paths:
        row = rows.get(path.resolve().relative_to(dataset_root).as_posix())
        if row is None:
            raise ValueError(f"Image missing from provenance: {path}")
        if row["source"] == "own" and row.get("eligible") == "1":
            if row.get("split") != "val":
                raise ValueError("Own evaluation requires manifest split=val")
            selected.append(path)
        else:
            raise ValueError(f"Validation must contain only eligible own images: {path}")
    paths = selected
    if not paths:
        raise ValueError("No eligible own validation images; public images cannot replace own holdout")
    gt = {path.relative_to(args.images_dir).as_posix():read_labels(args.labels_dir/path.relative_to(args.images_dir).with_suffix(".txt"),read_image(path).size) for path in paths}
    fingerprint = hashlib.sha256(json.dumps(gt, sort_keys=True).encode("utf-8"))
    for path in paths:
        fingerprint.update(bytes.fromhex(sha256(path)))
    settings = Settings()
    if args.device:
        settings = replace(settings, device="xpu:0" if args.device == "xpu" else args.device)
    detector = make_detector(args.weights, settings)
    results, ms = predict_images(detector,paths,args.images_dir,AP_CONF)
    pred = {r["image"]:r["detections"] for r in results}
    conf = args.conf
    sweep = []
    if args.sweep:
        sweep = [compute_metrics(gt,pred,round(.15+i*.05,2),args.iou) for i in range(12)]
        best = max(sweep,key=lambda m:(m["macro_f1"],-m["mae_per_image_class"],-m["conf"]))
        conf = best["conf"]
    metrics = compute_metrics(gt,pred,conf,args.iou)
    negatives = [image for image, boxes in gt.items() if not boxes]
    false_positives = [sum(box["confidence"] >= conf for box in pred[image]) for image in negatives]
    metrics.update(mean_inference_ms=ms, hardware=hardware(), inference=inference_config(detector.settings),
                   weights_sha256=sha256(args.weights),holdout_sha256=fingerprint.hexdigest(),
                   ap_conf=AP_CONF, split="own_holdout", timing_conf=AP_CONF,
                   empty_images=len(negatives), empty_images_with_detections=sum(n > 0 for n in false_positives),
                   empty_false_positives=sum(false_positives),
                   sweep=[{k:m[k] for k in ("conf","macro_f1","mae_per_image_class")} for m in sweep])
    metrics["inference"]["conf"] = conf
    write_json(args.output_dir/"metrics.json",metrics)
    write_json(args.output_dir/"predictions_ap.json",results)
    report = markdown(metrics)
    (args.output_dir/"metrics.md").write_text(report,encoding="utf-8")
    save_errors(args.images_dir,gt,pred,conf,args.output_dir/"errors")
    print(report)


if __name__ == "__main__":
    main()

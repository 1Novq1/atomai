"""Organizer inference from a precommitted freeze; no tuning or label input."""
import argparse
import csv
import json
import sys
import subprocess
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.config import AP_CONF, CANONICAL_CLASSES
from app.detector import Detection, draw_detections
from ml.common import hardware, images_in, make_detector, predict_images, probability, read_image, sha256, write_json
from ml.freeze import validate_manifest


def json_payload(results,id_base=1):
    payload = []
    for r in results:
        payload.append(r | {"detections":[d | {"yolo_class_id":d["class_id"],"class_id":d["class_id"]+id_base} for d in r["detections"]]})
    return {"id_base":id_base,"bbox_format":"xyxy_pixels_exif_oriented","images":payload}


def export_predictions(results, output, fmt, id_base=1):
    """JSON/CSV default to PDF IDs 1..4. YOLO ALWAYS uses 0..3."""
    output.mkdir(parents=True,exist_ok=True)
    if fmt == "json":
        write_json(output/"predictions.json",json_payload(results,id_base))
    elif fmt == "csv":
        with (output/"predictions.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image","width","height","class_id","yolo_class_id","class_name","confidence","x1","y1","x2","y2"])
            for r in results:
                if not r["detections"]:
                    writer.writerow([r["image"],*r["size"],"","","","","","","",""])
                for d in r["detections"]:
                    writer.writerow([r["image"],*r["size"],d["class_id"]+id_base,d["class_id"],d["class_name"],d["confidence"],*d["bbox"]])
    elif fmt == "yolo":
        for r in results:
            w,h = r["size"]
            rows = []
            for d in r["detections"]:
                x1,y1,x2,y2 = d["bbox"]
                rows.append(f"{d['class_id']} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}")
            target = output/"labels"/Path(r["image"]).with_suffix(".txt")
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text("\n".join(rows)+("\n" if rows else ""),encoding="utf-8")
        write_json(output/"confidence.json",results)  # standard YOLO txt remains exactly five columns
    else:
        raise ValueError("Unknown export format")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--images-dir",type=Path,required=True)
    p.add_argument("--freeze",type=Path,default=Path("configs/frozen.json"))
    p.add_argument("--conf",type=probability,help="Must match freeze; default: frozen shared configuration")
    p.add_argument("--output-dir",type=Path,default=Path("runs/organizer"))
    p.add_argument("--format",choices=["json","csv","yolo"],default="json")
    p.add_argument("--id-base",type=int,choices=[0,1],default=1,help="JSON/CSV class IDs; PDF=1; YOLO always 0")
    p.add_argument("--visualize",type=int,default=0)
    args = p.parse_args()
    frozen = json.loads(args.freeze.read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[1]
    relative = args.freeze.resolve().relative_to(root).as_posix()
    try:
        committed = subprocess.check_output(["git","show",f"HEAD:{relative}"],cwd=root)
    except subprocess.CalledProcessError as exc:
        raise ValueError("Commit the freeze manifest before opening organizer data") from exc
    if json.loads(committed) != frozen:
        raise ValueError("Freeze differs from committed version")
    settings = validate_manifest(frozen,args.weights,args.conf)
    paths = images_in(args.images_dir)
    if args.visualize < 0:
        p.error("visualize must be nonnegative")
    # Preserve previous results. Different output folders permit serialization in each format.
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Output directory is not empty; preserve the original run")
    detector = make_detector(args.weights,settings)
    results, ms = predict_images(detector,paths,args.images_dir,settings.conf_threshold)
    export_predictions(results,args.output_dir,args.format,args.id_base)
    # Preserve a separate ranked low-threshold stream for organizer AP. Never
    # evaluate AP from the operating-point exports or choose conf on this data.
    ap_results, ap_ms = predict_images(detector,paths,args.images_dir,AP_CONF)
    write_json(args.output_dir/"predictions_ap.json",json_payload(ap_results,args.id_base))
    counts = {c:0 for c in CANONICAL_CLASSES}
    for r in results:
        for d in r["detections"]:
            counts[d["class_name"]] += 1
    write_json(args.output_dir/"run_summary.json",{"images":len(paths),"expected_images":100,
               "expected_count_match":len(paths)==100,"empty_predictions":sum(not r["detections"] for r in results),
               "class_counts":counts,"mean_inference_ms":ms,"hardware":hardware(),"freeze":frozen,
               "timing_conf":settings.conf_threshold,"mean_inference_ms_ap":ap_ms,"ap_conf":AP_CONF,
               "freeze_file_sha256":sha256(args.freeze),"image_sha256":{p.relative_to(args.images_dir).as_posix():sha256(p) for p in paths},
               "format":args.format,"export_id_base":0 if args.format=="yolo" else args.id_base,
               "note":"No ground truth supplied: quality metrics and actual empty-frame count are unknown."})
    for i, r in enumerate(results[:args.visualize]):
        canvas = draw_detections(read_image(args.images_dir/r["image"]),[Detection(**d) for d in r["detections"]])
        canvas.save(args.output_dir/f"preview_{i:03d}.jpg")
    print(f"Saved {len(results)} images; {ms:.2f} ms/image. Quality metrics require organizer ground truth.")


if __name__ == "__main__":
    main()

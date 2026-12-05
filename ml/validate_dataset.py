"""Audit YOLO data and OWN-photo quotas; provenance is required, never inferred."""
from __future__ import annotations
import argparse
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from app.config import CANONICAL_CLASSES
from ml.common import images_in, read_image, read_labels, write_json


def dhash(image):
    """64-bit perceptual difference hash; matches need human review."""
    pixels = list(image.convert("L").resize((9,8)).getdata())
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | (pixels[y*9+x] > pixels[y*9+x+1])
    return value


def empty_stats():
    return {"photos":0,"with_objects":0,"empty":0,"instances":{c:0 for c in CANONICAL_CLASSES}}


def validate_dataset(root, manifest=None):
    root = Path(root).resolve()
    manifest = Path(manifest) if manifest else root/"provenance.csv"
    errors, records, provenance = [], [], {}
    try:
        with manifest.open(encoding="utf-8-sig",newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["image"].replace("\\","/")
                if key in provenance:
                    errors.append(f"Duplicate manifest entry: {key}")
                provenance[key] = row
    except (OSError,KeyError) as exc:
        errors.append(f"Missing/invalid provenance manifest: {exc}")
    stats = {s:{source:empty_stats() for source in ("own","public","unknown")} for s in ("train","val")}
    groups = defaultdict(set)
    originals = defaultdict(set)
    seen = set()
    for split in stats:
        try:
            paths = images_in(root/"images"/split)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        for path in paths:
            key = path.relative_to(root).as_posix()
            seen.add(key)
            row = provenance.get(key,{})
            if row.get("split") != split:
                errors.append(f"Manifest split mismatch: {key}")
            source = row.get("source","unknown")
            if source not in ("own","public"):
                errors.append(f"Missing source=own/public: {key}")
                source = "unknown"
            if split == "val" and (source != "own" or row.get("eligible") != "1"):
                errors.append(f"Validation must contain only eligible own images: {key}")
            if not row.get("series_id") or not row.get("original_id"):
                errors.append(f"Missing series_id/original_id: {key}")
            else:
                groups[row["series_id"]].add(split)
                originals[row["original_id"]].add(split)
            try:
                image = read_image(path)
                label = root/"labels"/split/path.relative_to(root/"images"/split).with_suffix(".txt")
                boxes = read_labels(label,image.size)
            except (OSError,ValueError) as exc:
                errors.append(str(exc))
                continue
            # Public photos cannot satisfy own quotas. Own augmented / adjacent copies
            # must be marked eligible=0 by the photographer.
            eligible = source != "own" or row.get("eligible") == "1"
            if source == "own" and row.get("eligible") not in ("0","1"):
                errors.append(f"Own image requires eligible=0/1: {key}")
            if eligible:
                s = stats[split][source]
                s["photos"] += 1
                s["with_objects" if boxes else "empty"] += 1
                for box in boxes:
                    s["instances"][CANONICAL_CLASSES[box["class_id"]]] += 1
            records.append({"image":key,"split":split,"source":source,"eligible":eligible,
                            "original_id":row.get("original_id"),
                            "md5":hashlib.md5(path.read_bytes()).hexdigest(),"dhash":dhash(image)})
        label_root = root/"labels"/split
        image_stems = {p.relative_to(root/"images"/split).with_suffix("").as_posix() for p in paths}
        for label in label_root.rglob("*.txt"):
            if label.relative_to(label_root).with_suffix("").as_posix() not in image_stems:
                errors.append(f"Orphan label: {label}")
    for key in provenance.keys()-seen:
        errors.append(f"Manifest image not found: {key}")
    for name, splits in groups.items():
        if len(splits)>1:
            errors.append(f"Capture series crosses train/val: {name}")
    for name, splits in originals.items():
        if len(splits)>1:
            errors.append(f"Original crosses train/val: {name}")
    duplicates = []
    splits = {split: [r for r in records if r["split"] == split] for split in stats}
    for a in splits["train"]:
        for b in splits["val"]:
            exact = a["md5"]==b["md5"]
            near = (a["dhash"]^b["dhash"]).bit_count() <= 2
            if exact or near:
                duplicates.append([a["image"],b["image"],"exact" if exact else "perceptual-review"])
    counted = {}
    for record in records:
        if record["source"] == "own" and record["eligible"]:
            for field in ("md5", "original_id"):
                key = (field, record[field])
                if record[field] and key in counted:
                    errors.append(f"Own original counted twice: {counted[key]} / {record['image']}")
                    break
            for field in ("md5", "original_id"):
                counted.setdefault((field, record[field]), record["image"])
    if duplicates:
        errors.append("Train/val exact or perceptual duplicates require resolution")
    checks = []
    def check(name,actual,minimum):
        checks.append({"requirement":name,"actual":actual,"minimum":minimum,"pass":actual>=minimum})
    for split, photos, negatives, instances in (("train",150,30,40),("val",50,10,15)):
        s = stats[split]["own"]
        check(split+" own photos",s["photos"],photos)
        check(split+" own empty",s["empty"],negatives)
        for name, n in s["instances"].items():
            check(split+" own "+name,n,instances)
    check("total own photos",sum(s["own"]["photos"] for s in stats.values()),200)
    check("total own with objects",sum(s["own"]["with_objects"] for s in stats.values()),160)
    check("total own empty",sum(s["own"]["empty"] for s in stats.values()),40)
    for name in CANONICAL_CLASSES:
        check("total own "+name,sum(s["own"]["instances"][name] for s in stats.values()),60)
    return {"pass":not errors and all(c["pass"] for c in checks),"stats":stats,"checks":checks,"errors":errors,"duplicates":duplicates,
            "note":"Perceptual matches and eligibility need human audit; hashes cannot prove ownership or absence of all transformed copies."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("datasets/fruit"),help="Dataset root: images/{train,val}, labels/{train,val}")
    p.add_argument("--manifest",type=Path)
    p.add_argument("--output",type=Path,default=Path("runs/dataset_validation.json"))
    args = p.parse_args()
    report = validate_dataset(args.data,args.manifest)
    print("Requirement                       Actual Minimum Status")
    for c in report["checks"]:
        print(f"{c['requirement']:34} {c['actual']:6} {c['minimum']:7} {'PASS' if c['pass'] else 'FAIL'}")
    for split, sources in report["stats"].items():
        for source, counts in sources.items():
            print(split,source,counts)
    for error in report["errors"]:
        print("ERROR:",error)
    write_json(args.output,report)
    print("PASS" if report["pass"] else "FAIL")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Build a train-only YOLO dataset from audited public sources, with provenance."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.request
from urllib.parse import quote
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path, PurePosixPath

import yaml
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import CANONICAL_CLASSES
from ml.common import EXTENSIONS, read_labels, sha256, write_json

NAMES = dict(enumerate(CANONICAL_CLASSES))
DFV16 = {"apple red": 0, "apple yellow": 0, "banana": 1, "pear": 2, "orange": 3}
BANANA = dict.fromkeys(("unripe", "ripe", "overripe"), 1)
OPEN_IMAGES_CLASSES = {"/m/014j1m": "apple", "/m/09qck": "banana", "/m/061_f": "pear", "/m/0cyhj_": "orange"}
FRUITS360_CLASSES = ("Mandarine 1", "Clementine 1", "Lemon 1", "Lemon Meyer 1")
FIELDS = ["image", "split", "source", "series_id", "original_id", "eligible", "public_dataset", "source_ref"]


def from_built_dataset(root):
    root = root.resolve()
    with (root / "provenance.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            image = (root / row["image"]).resolve()
            if row["source"] != "public" or row["split"] != "train" or image.parent != root / "images" / "train":
                raise ValueError(f"Expected a public training image: {image}")
            label = root / "labels" / "train" / image.with_suffix(".txt").name
            yield row["public_dataset"], row["source_ref"], image.suffix.lower(), image.read_bytes(), label.read_text(encoding="utf-8").splitlines()


def from_kaggle(path):
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        for name in sorted(names):
            image = PurePosixPath(name)
            if image.suffix.lower() not in EXTENSIONS or "train" not in image.parts[:-1]:
                continue
            annotation = image.with_suffix(".xml").as_posix()
            if annotation not in names:
                raise ValueError(f"Missing VOC annotation for {name}")
            xml = ET.fromstring(archive.read(annotation))
            objects = xml.findall("object")
            labels = [obj.findtext("name", "").strip().lower() for obj in objects]
            # Use this source for apple and banana. Leave generic citrus out entirely.
            if not labels or any(label not in ("apple", "banana") for label in labels):
                continue
            raw = archive.read(name)
            with Image.open(BytesIO(raw)) as decoded:
                width, height = decoded.size
            declared = (int(xml.findtext("size/width", "0")), int(xml.findtext("size/height", "0")))
            if all(declared) and declared != (width, height):
                print(f"Skipping an image whose declared size differs from its pixels: {name}", file=sys.stderr)
                continue
            rows = []
            for obj, label in zip(objects, labels):
                box = obj.find("bndbox")
                x1, y1, x2, y2 = (float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
                cls = CANONICAL_CLASSES.index(label)
                rows.append(f"{cls} {(x1+x2)/(2*width):.9f} {(y1+y2)/(2*height):.9f} "
                            f"{(x2-x1)/width:.9f} {(y2-y1)/height:.9f}")
            yield "kaggle-mbkinaci", image.as_posix(), image.suffix.lower(), raw, rows


def from_yolo_zip(path, source, mapping, splits=("train",)):
    with zipfile.ZipFile(path) as archive:
        members = [PurePosixPath(name) for name in archive.namelist()]
        for config in sorted((p for p in members if p.name in ("data.yaml", "data.yml") and "__MACOSX" not in p.parts),
                             key=lambda p: len(p.parts)):
            data = yaml.safe_load(archive.read(config.as_posix()))
            names = data.get("names", [])
            names = names.items() if isinstance(names, dict) else enumerate(names)
            classes = {int(index): mapping.get(str(name).lower().replace("_", " ").replace("-", " ").strip())
                       for index, name in names}
            if not set(mapping.values()) <= set(classes.values()):
                continue
            accepted = []
            for split in splits:
                for images, labels in ((f"{split}/images", f"{split}/labels"), (f"images/{split}", f"labels/{split}")):
                    prefix = config.parent / images
                    accepted.extend((image, config.parent / labels / image.relative_to(prefix).with_suffix(".txt"))
                                    for image in members if image.is_relative_to(prefix) and image.suffix.lower() in EXTENSIONS)
            if accepted:
                for image, label in accepted:
                    original = image.relative_to(config.parent).as_posix()
                    mapped = []
                    for row in archive.read(label.as_posix()).decode("utf-8-sig").splitlines():
                        if not row.strip():
                            continue
                        cls, *coords = row.split()
                        target = classes[int(cls)]
                        if target is not None:
                            mapped.append(" ".join([str(target), *coords]))
                    yield source, original, image.suffix.lower(), archive.read(image.as_posix()), mapped
                return
        raise ValueError(f"Could not locate a compatible YOLO train split in {path}")


def open_images_index(path):
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    images = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            label = OPEN_IMAGES_CLASSES.get(row["LabelName"])
            if label:
                bbox = [float(row[key]) for key in ("XMin", "YMin", "XMax", "YMax")]
                flags = {key: row["Is" + key] == "1" for key in ("GroupOf", "Depiction", "Inside")}
                images[row["ImageID"]].append(dict(flags, bbox=bbox, **{"class": label}))
    return images


def from_open_images(path, workers):
    data = open_images_index(path)
    rejected = ("GroupOf", "Depiction", "Inside")

    def fetch(item):
        image_id, objects = item
        # Skip generic citrus and ambiguous target annotations across the whole frame.
        if any(obj["class"] not in ("apple", "pear") or any(obj[flag] for flag in rejected) for obj in objects):
            return None
        rows = []
        for obj in objects:
            x1, y1, x2, y2 = obj["bbox"]
            cls = CANONICAL_CLASSES.index(obj["class"])
            rows.append(f"{cls} {(x1+x2)/2:.9f} {(y1+y2)/2:.9f} {x2-x1:.9f} {y2-y1:.9f}")
        if not rows:
            return None
        url = f"https://open-images-dataset.s3.amazonaws.com/train/{image_id}.jpg"
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=20) as response:
                    return "openimages-v7", image_id, ".jpg", response.read(), rows
            except OSError as exc:
                if attempt == 2:
                    print(f"Unavailable source image {image_id}: {exc}", file=sys.stderr, flush=True)
                else:
                    time.sleep(attempt + 1)
        return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(fetch, sorted(data.items())):
            if record is not None:
                yield record


def from_fruits360(ref):
    """Sparse isolated citrus negatives. Successive rotations are from the same fruit."""
    repo = "https://api.github.com/repos/fruits-360/fruits-360-100x100"
    headers = {"User-Agent": "FruitLens dataset preparation"}
    for label in FRUITS360_CLASSES:
        path = f"Training/{label}"
        request = urllib.request.Request(f"{repo}/contents/{quote(path)}?ref={quote(ref, safe='')}", headers=headers)
        with urllib.request.urlopen(request, timeout=30) as response:
            entries = [entry for entry in json.load(response) if PurePosixPath(entry["name"]).suffix.lower() in EXTENSIONS]
        entries.sort(key=lambda entry: entry["name"])
        # The source photographs repeated rotations. Keep a small supplement for each fruit type.
        count = min(len(entries), 8)
        for i in range(count):
            entry = entries[i * len(entries) // count]
            with urllib.request.urlopen(entry["download_url"], timeout=20) as response:
                yield "fruits360-citrus", f"{ref}/{entry['path']}", PurePosixPath(entry["name"]).suffix.lower(), response.read(), []


def assemble(output, sources):
    # A completed dataset is published in one rename. Failed builds leave their logs and staging data.
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    staging = output.with_name(output.name + ".building")
    staging.mkdir(parents=True, exist_ok=False)
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (staging / kind / split).mkdir(parents=True)
    seen = set()
    counts = {}
    with (staging / "provenance.csv").open("w", encoding="utf-8", newline="") as stream:
        manifest = csv.DictWriter(stream, fieldnames=FIELDS)
        manifest.writeheader()
        for records in sources:
            for source, original, suffix, raw, rows in records:
                stats = counts.setdefault(source, Counter())
                digest = hashlib.sha256(raw).hexdigest()
                if digest in seen:
                    stats["exact_duplicates_skipped"] += 1
                    continue
                name = f"{source}_{digest[:24]}"
                image_path = Path("images", "train", name + suffix)
                label_path = staging / "labels" / "train" / (name + ".txt")
                with Image.open(BytesIO(raw)) as image:
                    if image.format not in ("JPEG", "PNG"):
                        stats["unsupported_format_skipped"] += 1
                        continue
                    if image.getexif().get(274, 1) != 1:
                        stats["exif_orientation_skipped"] += 1
                        continue
                    image.load()
                    label_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
                    try:
                        boxes = read_labels(label_path, image.size)
                    except ValueError as exc:
                        label_path.unlink()
                        print(f"Invalid source boxes in {source}/{original}: {exc}", file=sys.stderr, flush=True)
                        stats["invalid_labels_skipped"] += 1
                        continue
                (staging / image_path).write_bytes(raw)
                seen.add(digest)
                stats["photos"] += 1
                stats["empty"] += not boxes
                stats.update(NAMES[box["class_id"]] for box in boxes)
                series = str(PurePosixPath(original).parent) if source == "fruits360-citrus" else name
                manifest.writerow(dict(image=image_path.as_posix(), split="train", source="public", series_id=series,
                                       original_id=digest, eligible=0, public_dataset=source, source_ref=original))
    if not seen:
        raise ValueError("No source images were accepted")
    config = dict(path=".", train="images/train", val="images/val", names=NAMES)
    (staging / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(staging / "public_stats.json", {"train_only": True, "sources": counts})
    for attempt in range(5):
        try:
            staging.rename(output)
            break
        except PermissionError:
            if sys.platform != "win32" or attempt == 4 or output.exists():
                raise
            time.sleep(1)
    print(json.dumps(counts, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dfv16", type=Path)
    parser.add_argument("--dfv16-splits", nargs="+", choices=("train", "val", "valid", "test"), default=["train"],
                        help="Public source splits to merge into training. Own validation stays separate")
    parser.add_argument("--banana", type=Path)
    parser.add_argument("--kaggle", type=Path, help="mbkinaci/fruit-images-for-object-detection archive")
    parser.add_argument("--merge-public", type=Path, action="append", default=[], help="Reuse a previously assembled train-only directory")
    parser.add_argument("--fruits360-ref", help="Fruits-360 commit for isolated mandarin, clementine and lemon negatives")
    parser.add_argument("--open-images", type=Path, help="Official Open Images V7 train box CSV or filtered JSON index")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not any((args.dfv16, args.banana, args.kaggle, args.open_images, args.merge_public, args.fruits360_ref)) or args.workers < 1:
        parser.error("Supply at least one source and a positive worker count")
    sources = []
    if args.dfv16:
        expected = "9469e193fa705cb465bbb1c3efa638b4"
        with args.dfv16.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != expected:
                raise ValueError("DFV16 archive does not match the Zenodo checksum")
        sources.append(from_yolo_zip(args.dfv16, "dfv16", DFV16, tuple(dict.fromkeys(args.dfv16_splits))))
    if args.banana:
        print(f"Banana archive SHA256: {sha256(args.banana)}")
        sources.append(from_yolo_zip(args.banana, "banana-ripeness", BANANA))
    if args.kaggle:
        print(f"Kaggle archive SHA256: {sha256(args.kaggle)}")
        sources.append(from_kaggle(args.kaggle))
    if args.open_images:
        print(f"Open Images index SHA256: {sha256(args.open_images)}")
        sources.append(from_open_images(args.open_images, args.workers))
    sources.extend(from_built_dataset(root) for root in args.merge_public)
    if args.fruits360_ref:
        sources.append(from_fruits360(args.fruits360_ref))
    assemble(args.output, sources)


if __name__ == "__main__":
    main()

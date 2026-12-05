"""Shared image loading, inference, hardware reporting and artifact helpers."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from PIL import Image

from app.config import AP_CONF, CANONICAL_CLASSES, PREPROCESSING, Settings
from app.detector import YoloDetector
from app.storage import load_image

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def probability(value):
    value = float(value)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError("Expected a number between 0 and 1")
    return value


def images_in(folder):
    folder = Path(folder)
    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise ValueError(f"No JPEG/PNG images in {folder}")
    # Label paths must be unambiguous, even with both photo.jpg and photo.png.
    stems = [p.relative_to(folder).with_suffix("").as_posix() for p in paths]
    if len(set(stems)) != len(stems):
        raise ValueError("Image names collide after removing extensions")
    return paths


def read_image(path):
    raw = Path(path).read_bytes()
    return load_image(raw, max(15, len(raw)//(1024*1024)+1))[0]


def read_labels(path, size):
    """Explicit empty .txt means negative; missing/invalid labels are errors."""
    w, h = size
    boxes = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{path}:{i}: expected class cx cy w h")
        import math
        cls, cx, cy, bw, bh = map(float, fields)
        if not all(math.isfinite(x) for x in (cls, cx, cy, bw, bh)):
            raise ValueError(f"{path}:{i}: nonfinite label")
        if cls not in range(4) or not (0 < bw <= 1 and 0 < bh <= 1):
            raise ValueError(f"{path}:{i}: invalid class or size")
        x1, y1, x2, y2 = cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2
        if min(x1, y1) < -1e-6 or max(x2, y2) > 1+1e-6:
            raise ValueError(f"{path}:{i}: box outside image")
        boxes.append({"class_id": int(cls), "bbox": [max(0,x1)*w, max(0,y1)*h, min(1,x2)*w, min(1,y2)*h]})
    return boxes


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def runtime_versions():
    versions = {}
    for name in ("ultralytics", "torch", "torchvision", "pillow", "numpy"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def source_fingerprint():
    root = Path(__file__).resolve().parents[1]
    # Freeze the submitted sources, excluding unrelated local annotation tools.
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "app", "ml"], cwd=root).decode("utf-8")
    paths = sorted(name for name in tracked.split("\0") if name.endswith(".py"))
    if not paths:
        raise ValueError("No tracked application sources; freeze from the project Git checkout")
    return {name: hashlib.sha256((root/name).read_text(encoding="utf-8").replace("\r\n", "\n").encode()).hexdigest()
            for name in paths}


def hardware():
    import psutil
    result = {"platform": platform.platform(), "python": platform.python_version(),
              "cpu": platform.processor(), "logical_cpus": psutil.cpu_count(),
              "ram_gb": round(psutil.virtual_memory().total/1024**3, 2),
              "cuda": False, "mps": False, "gpus": [], "xpu_devices": [], "versions": runtime_versions()}
    try:
        import torch
        result.update(cuda=torch.cuda.is_available(), mps=torch.backends.mps.is_available())
        result["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            result["xpu_devices"] = [torch.xpu.get_device_name(i) for i in range(torch.xpu.device_count())]
    except ImportError:
        pass
    return result


def git_revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True).strip()


def inference_config(settings):
    return {"conf": settings.conf_threshold, "nms_iou": settings.iou_threshold,
            "imgsz": settings.imgsz, "device": settings.device, "preprocessing": PREPROCESSING,
            "class_names": list(CANONICAL_CLASSES), "max_det": 300,
            "augment": False, "half": False, "rect": True, "ap_conf": AP_CONF}


def make_detector(weights, settings=None):
    settings = replace(settings or Settings(), weights_path=str(Path(weights).resolve()), class_map_override=None)
    detector = YoloDetector(settings)
    detector.load()
    if detector.model_names != dict(enumerate(CANONICAL_CLASSES)):
        raise ValueError("Evaluation requires trained classes 0:apple,1:banana,2:pear,3:orange; COCO fallback is not valid")
    return detector


def predict_images(detector, paths, root, conf):
    """One warmup outside timing; sync GPU. Includes preprocessing/NMS, excludes disk I/O."""
    detector.detect(read_image(paths[0]), conf=conf)
    output, timings = [], []
    for path in paths:
        image = read_image(path)
        _sync(detector.settings.device)
        start = time.perf_counter()
        detections = detector.detect(image, conf=conf)
        _sync(detector.settings.device)
        timings.append((time.perf_counter()-start)*1000)
        output.append({"image": path.relative_to(root).as_posix(), "size": list(image.size),
                       "detections": [d.to_dict() for d in detections]})
    return output, sum(timings)/len(timings)


def _sync(device):
    import torch
    device = str(device)
    if device.startswith("xpu"):
        torch.xpu.synchronize(device)
    elif (device.startswith("cuda") or device.isdigit()) and torch.cuda.is_available():
        torch.cuda.synchronize(int(device) if device.isdigit() else device)
    elif device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()

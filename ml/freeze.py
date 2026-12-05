"""Freeze before organizer data opens; commit manifest and do not regenerate afterwards."""
import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.config import DEFAULT_CONF, Settings
from ml.common import git_revision, inference_config, make_detector, probability, runtime_versions, sha256, source_fingerprint, write_json


def create_manifest(weights, conf=DEFAULT_CONF):
    detector = make_detector(weights,replace(Settings(),conf_threshold=conf))
    return {"created_at":datetime.now(timezone.utc).isoformat(),"git_revision":git_revision(),
            "weights_sha256":sha256(weights),"inference":inference_config(detector.settings),
            "versions":runtime_versions(),"source_sha256":source_fingerprint()}


def validate_manifest(manifest, weights, conf=None):
    if manifest["source_sha256"] != source_fingerprint():
        raise ValueError("Code changed after freeze; only README may change after organizer run")
    if sha256(weights) != manifest["weights_sha256"]:
        raise ValueError("Weights differ from frozen SHA256")
    if conf is not None and conf != manifest["inference"]["conf"]:
        raise ValueError("Organizer confidence must equal frozen confidence")
    config = manifest["inference"]
    settings = replace(Settings(),weights_path=str(weights),conf_threshold=config["conf"],
                       iou_threshold=config["nms_iou"],imgsz=config["imgsz"],device=config["device"])
    if inference_config(settings) != config:
        raise ValueError("Preprocessing/inference differs from frozen manifest")
    if runtime_versions() != manifest["versions"]:
        raise ValueError("Inference library versions differ from frozen manifest")
    return settings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--conf",type=probability,default=DEFAULT_CONF)
    p.add_argument("--output",type=Path,default=Path("configs/frozen.json"))
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("Freeze already exists. Do not replace it after organizer data opens.")
    write_json(args.output,create_manifest(args.weights,args.conf))
    print(f"Frozen: {args.output}. Commit/tag before opening organizer data.")


if __name__ == "__main__":
    main()

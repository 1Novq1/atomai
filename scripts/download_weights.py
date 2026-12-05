"""Explicit online provisioning. App and evaluation never download weights implicitly."""
import argparse
import hashlib
import os
import re
import urllib.request
from pathlib import Path


def download(url, output, expected_sha256=None):
    output = Path(output)
    if output.exists():
        if not output.is_file() or output.stat().st_size==0:
            raise ValueError("Existing weights are empty or not a file")
        if expected_sha256 and hashlib.sha256(output.read_bytes()).hexdigest()!=expected_sha256.lower():
            raise ValueError("Existing file checksum mismatch")
        return "Existing file verified"
    if not url.startswith("https://"):
        raise ValueError("Use an HTTPS URL")
    output.parent.mkdir(parents=True,exist_ok=True)
    temp = output.with_suffix(output.suffix+".part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url,timeout=60) as response, temp.open("wb") as stream:
            if "text/html" in response.headers.get("Content-Type",""):
                raise ValueError("Received HTML (possibly Drive confirmation), not weights; use a direct download URL")
            for block in iter(lambda: response.read(1024*1024),b""):
                stream.write(block)
                digest.update(block)
        if temp.stat().st_size==0:
            raise ValueError("Downloaded file is empty")
        with temp.open("rb") as stream:
            if stream.read(128).lstrip().lower().startswith((b"<!doctype html",b"<html")):
                raise ValueError("Received HTML instead of weights")
        if expected_sha256 and digest.hexdigest()!=expected_sha256.lower():
            raise ValueError("Downloaded file checksum mismatch")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return f"Downloaded {output}; SHA256={digest.hexdigest()}"


def download_drive(drive_id,output,expected_sha256=None):
    output = Path(output)
    if output.exists():
        return download("",output,expected_sha256)
    import gdown
    output.parent.mkdir(parents=True,exist_ok=True)
    temp = output.with_suffix(output.suffix+".part")
    try:
        result = gdown.download(id=drive_id,output=str(temp),quiet=False,use_cookies=False)
        if not result:
            raise ValueError("Google Drive download failed; verify public file access")
        download("",temp,expected_sha256)  # nonempty file and optional checksum
        with temp.open("rb") as stream:
            if stream.read(128).lstrip().lower().startswith((b"<!doctype html",b"<html")):
                raise ValueError("Received a Drive HTML page instead of model weights")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return f"Downloaded {output}; SHA256={hashlib.sha256(output.read_bytes()).hexdigest()}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--url",default=None)
    group.add_argument("--drive-id")
    p.add_argument("--output",type=Path,default=Path("weights/best.pt"))
    p.add_argument("--sha256")
    args = p.parse_args()
    url = args.url or os.getenv("WEIGHTS_URL")
    if args.drive_id:
        if not re.fullmatch(r"[A-Za-z0-9_-]+",args.drive_id):
            p.error("Invalid Drive ID")
        print(download_drive(args.drive_id,args.output,args.sha256))
        return
    if not url and not args.output.exists():
        p.error("Provide --url, --drive-id or WEIGHTS_URL")
    print(download(url or "",args.output,args.sha256))


if __name__ == "__main__":
    main()

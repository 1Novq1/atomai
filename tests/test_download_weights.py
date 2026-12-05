import io
import hashlib
from pathlib import Path
import pytest
from scripts.download_weights import download


class Response(io.BytesIO):
    headers={"Content-Type":"application/octet-stream"}


def test_download_is_atomic_and_checks_sha256(tmp_path,monkeypatch):
    content=b"synthetic-weight-download-test"
    monkeypatch.setattr("urllib.request.urlopen",lambda *a,**kw:Response(content))
    target=tmp_path/"best.pt"
    with pytest.raises(ValueError,match="checksum"):
        download("https://example.test/best.pt",target,"0"*64)
    assert not target.exists() and not target.with_suffix('.pt.part').exists()
    download("https://example.test/best.pt",target,hashlib.sha256(content).hexdigest())
    assert target.read_bytes()==content
    assert download("",target).startswith("Existing")


def test_html_is_not_installed_as_weights(tmp_path,monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen",lambda *a,**kw:Response(b"<!DOCTYPE html><html>confirm"))
    with pytest.raises(ValueError,match="HTML"):
        download("https://example.test/not-weights",tmp_path/"best.pt")
    assert not (tmp_path/"best.pt").exists()

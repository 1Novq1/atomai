import re
from pathlib import Path
from fastapi.testclient import TestClient
from app.config import Settings
from app.detector import YoloDetector
from app.main import app


def test_ui_health_and_local_assets():
    # Reuse existing injected fake if API tests have already initialized it.
    with TestClient(app) as client:
        assert client.get("/health").status_code==200
        assert client.get("/api/health").json()["status"]=="ok"
        html=client.get("/").text
        assert 'href="/static/styles.css"' in html
        assert client.get("/static/styles.css").status_code==200
        assert not re.search(r'(?:src|href)=[\"\']https?://',html)
        css=client.get("/static/styles.css").text
        assert "@import" not in css


def test_missing_weights_do_not_trigger_network(tmp_path):
    import pytest
    detector=YoloDetector(Settings(weights_path=str(tmp_path/"missing.pt")))
    with pytest.raises(FileNotFoundError,match="Local weights missing"):
        detector.load()

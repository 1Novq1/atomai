"""Сквозные тесты API с подменённым детектором (без загрузки YOLO)."""
import csv
import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.detector import Detection, build_class_map
from app.main import app


class FakeDetector:
    info = {"weights": "fake.pt", "custom": True, "loaded": True,
            "class_map": {}, "supported_classes": ["apple", "banana", "pear", "orange"], "conf_threshold": 0.25}

    def detect(self, image, conf=None):
        return [
            Detection(0, "apple", 0.91, [10, 10, 60, 60], 0),
            Detection(0, "apple", 0.80, [70, 10, 120, 60], 0),
            Detection(1, "banana", 0.75, [10, 70, 100, 110], 1),
            Detection(3, "orange", 0.66, [120, 70, 180, 130], 3),
        ]


@pytest.fixture(scope="module")
def client():
    app.state.detector = FakeDetector()
    with TestClient(app) as c:
        yield c


def _img(fmt="JPEG"):
    buf = io.BytesIO()
    Image.new("RGB", (200, 150), (200, 220, 240)).save(buf, fmt)
    return buf.getvalue()


def test_class_map():
    coco = {46: "banana", 47: "apple", 48: "sandwich", 49: "orange"}
    assert build_class_map(coco, None) == {46: "banana", 47: "apple", 49: "orange"}
    assert build_class_map({0: "a", 1: "b", 2: "c", 3: "d"}, None) == {0: "apple", 1: "banana", 2: "pear", 3: "orange"}
    custom = {0: "apple", 1: "banana", 2: "pear", 3: "orange"}
    assert build_class_map(custom, None) == custom


def test_index_and_config(client):
    assert client.get("/").status_code == 200
    cfg = client.get("/api/config").json()
    assert [c["name"] for c in cfg["classes"]] == ["apple", "banana", "pear", "orange"]
    assert cfg["classes"][0]["nutrition"]["fdc_id"] == 171688


def test_reject_non_image(client):
    r = client.post("/api/detect", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415
    buf = io.BytesIO(); Image.new("RGB", (10, 10)).save(buf, "GIF")
    r = client.post("/api/detect", files={"file": ("x.gif", buf.getvalue(), "image/gif")})
    assert r.status_code == 415


def test_full_flow(client):
    r = client.post("/api/detect", files={"file": ("fruits.png", _img("PNG"), "image/png")}, data={"conf": "0.3"})
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["counts"] == {"apple": 2, "banana": 1, "pear": 0, "orange": 1}
    assert res["default_weights_g"]["apple"] == 364
    assert client.get(res["annotated_url"]).status_code == 200

    r = client.post("/api/history", json={"analysis_id": res["analysis_id"],
                                           "weights_g": {"apple": 200, "banana": 100, "pear": 0, "orange": 0},
                                           "note": "тест"})
    assert r.status_code == 201, r.text
    rec = r.json()
    assert rec["total_kcal"] == pytest.approx(52 * 2 + 89)
    assert rec["nutrition"]["items"]["banana"]["fdc_id"] == 173944
    assert rec["created_at"].endswith(("Z", "+00:00"))
    assert client.get(rec["original_url"]).status_code == 200
    assert client.get(rec["annotated_url"]).headers["content-type"] == "image/jpeg"

    hist = client.get("/api/history").json()
    assert any(h["id"] == rec["id"] for h in hist)

    j = client.get(f"/api/history/{rec['id']}/export?format=json").json()
    assert j["records"][0]["counts"]["apple"] == 2 and len(j["records"][0]["detections"]) == 4

    r = client.get(f"/api/export?format=csv&ids={rec['id']}")
    rows = list(csv.DictReader(io.StringIO(r.content.decode("utf-8-sig"))))
    assert len(rows) == 1 and rows[0]["apple_count"] == "2" and rows[0]["pear_fdc_id"] == "169118"
    assert len(json.loads(rows[0]["detections_json"])) == 4

    all_json = client.get("/api/export?format=json").json()
    assert all_json["count"] >= 1

    assert client.delete(f"/api/history/{rec['id']}").status_code == 204
    assert client.get(f"/api/history/{rec['id']}").status_code == 404


def test_save_unknown_analysis(client):
    r = client.post("/api/history", json={"analysis_id": "0" * 32})
    assert r.status_code == 404


@pytest.mark.parametrize('error,status,message', [
    (FileNotFoundError('private-path/missing.pt'), 503, 'Файл модели не найден'),
    (RuntimeError('internal device failure'), 500, 'Модель не смогла обработать фото'),
])
def test_model_errors_are_actionable_in_russian(client, monkeypatch, error, status, message):
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(app.state.detector, 'detect', fail)
    response = client.post('/api/detect', files={'file': ('fruit.jpg', _img(), 'image/jpeg')})
    assert response.status_code == status
    assert message in response.json()['detail']
    assert str(error) not in response.text

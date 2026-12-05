import csv
import json
from dataclasses import replace
import pytest
from app.config import Settings
from ml.common import inference_config,runtime_versions,sha256,source_fingerprint
from ml.freeze import validate_manifest
from ml.predict_organizer import export_predictions


def test_source_fingerprint_uses_tracked_files_and_current_contents(tmp_path, monkeypatch):
    import hashlib
    import ml.common as common
    app_dir = tmp_path/'app'; app_dir.mkdir()
    (app_dir/'main.py').write_bytes(b'print(1)\r\n')
    (app_dir/'local_tool.py').write_text('unrelated helper')
    monkeypatch.setattr(common, '__file__', str(tmp_path/'ml'/'common.py'))
    monkeypatch.setattr(common.subprocess, 'check_output', lambda *args, **kwargs: b'app/main.py\0app/data.json\0')
    first = source_fingerprint()
    assert first == {'app/main.py': hashlib.sha256(b'print(1)\n').hexdigest()}
    (app_dir/'main.py').write_text('print(2)\n')
    assert source_fingerprint() != first


def manifest_for(weights):
    return {"weights_sha256":sha256(weights),"inference":inference_config(replace(Settings(),conf_threshold=.4)),
            "versions":runtime_versions(),"source_sha256":source_fingerprint()}


def test_frozen_weights_threshold_code_and_preprocessing(tmp_path):
    weights=tmp_path/"best.pt";weights.write_bytes(b"synthetic-checksum-fixture")
    manifest=manifest_for(weights)
    assert validate_manifest(manifest,weights).conf_threshold==.4
    with pytest.raises(ValueError,match="confidence"):
        validate_manifest(manifest,weights,.35)
    wrong=dict(manifest,inference=manifest["inference"]|{"preprocessing":"other"})
    with pytest.raises(ValueError,match="Preprocessing"):
        validate_manifest(wrong,weights)
    with pytest.raises(ValueError,match="Code changed"):
        validate_manifest(manifest|{"source_sha256":{}},weights)
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError,match="SHA256"):
        validate_manifest(manifest,weights)


@pytest.mark.parametrize("fmt",["json","csv","yolo"])
def test_organizer_exports_ids_and_empty_frames(tmp_path,fmt):
    results=[{"image":"nested/pear.jpg","size":[100,200],"detections":[
        {"class_id":2,"class_name":"pear","model_class_id":2,"confidence":.8,"bbox":[10,20,30,60]}]},
        {"image":"empty.png","size":[100,100],"detections":[]}]
    export_predictions(results,tmp_path,fmt)
    if fmt=="json":
        payload=json.loads((tmp_path/"predictions.json").read_text())
        assert payload["images"][0]["detections"][0]["class_id"]==3
        assert payload["images"][0]["detections"][0]["yolo_class_id"]==2
        assert payload["images"][1]["detections"]==[]
    elif fmt=="csv":
        with (tmp_path/"predictions.csv").open(encoding="utf-8-sig") as stream:
            rows=list(csv.DictReader(stream))
        assert rows[0]["class_id"]=="3" and rows[0]["yolo_class_id"]=="2"
        assert rows[1]["image"]=="empty.png" and rows[1]["class_id"]==""
    else:
        row=(tmp_path/"labels/nested/pear.txt").read_text().split()
        assert row[0]=="2" and len(row)==5
        assert list(map(float,row[1:]))==[.2,.2,.2,.2]
        assert (tmp_path/"labels/empty.txt").read_text()==""

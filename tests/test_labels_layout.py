import csv
from pathlib import Path
import pytest
from PIL import Image
from app.detector import place_label,rectangles_overlap
from ml.common import read_labels
from ml.validate_dataset import validate_dataset


def test_labels_stay_in_bounds_without_collisions():
    occupied=[]
    for anchor in [(0,0),(0,0),(195,95),(195,95),(10,10),(100,50)]:
        rect=place_label(anchor,(60,18),(200,100),occupied)
        assert rect is not None
        assert 0<=rect[0]<rect[2]<=200 and 0<=rect[1]<rect[3]<=100
        assert not any(rectangles_overlap(rect,old) for old in occupied)
        occupied.append(rect)
    assert place_label((0,0),(201,10),(200,100),[]) is None
    assert place_label((0,0),(200,100),(200,100),[(0,0,200,100)]) is None


def make_dataset(root):
    rows=[]
    for split,color in [("train","red"),("val","blue")]:
        image=root/f"images/{split}/one.png"
        image.parent.mkdir(parents=True)
        Image.new("RGB",(20,20),color).save(image)
        label=root/f"labels/{split}/one.txt"
        label.parent.mkdir(parents=True)
        label.write_text("0 0.5 0.5 0.5 0.5\n",encoding="utf-8")
        rows.append(dict(image=image.relative_to(root).as_posix(),split=split,source="own",series_id=split,original_id=split,eligible="1"))
    manifest=root/"provenance.csv"
    with manifest.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    return rows


def test_minidataset_counts_quotas_and_perceptual_leak(tmp_path):
    make_dataset(tmp_path)
    result=validate_dataset(tmp_path)
    assert not result["pass"]
    assert result["stats"]["train"]["own"]["photos"]==1
    assert result["stats"]["val"]["own"]["instances"]["apple"]==1
    assert result["duplicates"]  # solid colors share dHash, conservatively flagged for review
    assert any(not check["pass"] for check in result["checks"])


def test_public_data_never_satisfies_own_quota(tmp_path):
    make_dataset(tmp_path)
    p=tmp_path/"provenance.csv"
    p.write_text(p.read_text().replace(",own,",",public,"),encoding="utf-8")
    result=validate_dataset(tmp_path)
    assert result["stats"]["train"]["own"]["photos"]==0
    assert result["stats"]["train"]["public"]["photos"]==1


def test_missing_label_is_not_silently_empty(tmp_path):
    make_dataset(tmp_path)
    (tmp_path/"labels/train/one.txt").unlink()
    result=validate_dataset(tmp_path)
    assert result["errors"]
    assert result["stats"]["train"]["own"]["empty"]==0


@pytest.mark.parametrize("row",["4 .5 .5 .2 .2","0 nan .5 .2 .2","0 .1 .1 .9 .9","0 .5 .5 0 .2","0 .5 .5 .2"])
def test_malformed_labels_rejected(tmp_path,row):
    p=tmp_path/"x.txt";p.write_text(row)
    with pytest.raises(ValueError): read_labels(p,(100,100))

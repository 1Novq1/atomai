import csv
import io
import json
from datetime import datetime,timezone
import pytest
from app.export import to_csv,to_json
from app.models import AnalysisRecord
from app.nutrition import calculate,default_weights,load_reference


@pytest.mark.parametrize("name,fdc,values,piece,expected250",[
    ("apple",171688,[52,.26,.17,13.81,2.4],182,[130,.65,.43,34.53,6]),
    ("banana",173944,[89,1.09,.33,22.8,2.6],118,[222.5,2.73,.83,57,6.5]),
    ("pear",169118,[57,.36,.14,15.2,3.1],178,[142.5,.9,.35,38,7.75]),
    ("orange",169097,[47,.94,.12,11.8,2.4],131,[117.5,2.35,.3,29.5,6])])
def test_reference_and_portion_scaling(name,fdc,values,piece,expected250):
    keys = ["kcal","protein_g","fat_g","carbs_g","fiber_g"]
    food = load_reference()["foods"][name]
    assert food["fdc_id"]==fdc
    assert [food["per_100g"][k] for k in keys]==values
    result = calculate({name:250})
    assert [result["total"][k] for k in keys]==expected250
    assert default_weights({name:2})[name]==2*piece
    assert "100" in result["basis"] and "USDA" in result["source"]


def test_exports_keep_metadata_and_fdc_ids():
    nutrition = calculate({"apple":200,"banana":100})
    rec = AnalysisRecord(id=1,created_at=datetime.now(timezone.utc),original_filename="фото.png",
        original_path="images/a.png",annotated_path="images/a.jpg",image_width=100,image_height=100,
        model_weights="best.pt",conf_threshold=.35,counts={"apple":2,"banana":1},total_objects=3,
        weights_g={"apple":200,"banana":100},nutrition=nutrition,detections=[],note="test")
    payload = json.loads(to_json([rec]))
    row = next(csv.DictReader(io.StringIO(to_csv([rec]).lstrip('\ufeff'))))
    assert payload["records"][0]["nutrition"]["total"]["kcal"]==193
    assert row["apple_fdc_id"]=="171688" and row["banana_fdc_id"]=="173944"
    assert float(row["total_carbs_g"])==50.42
    assert "USDA" in row["nutrition_source"] and "100" in row["nutrition_basis"]
    assert json.loads(row["detections_json"])==[]


@pytest.mark.parametrize("weight",[-1,float("nan"),float("inf")])
def test_invalid_mass_rejected(weight):
    with pytest.raises(ValueError): calculate({"apple":weight})

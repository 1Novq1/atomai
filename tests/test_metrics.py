import pytest
from ml.metrics import average_precision, compute_metrics


def box(cls=0, confidence=None, bbox=None):
    d = {"class_id":cls,"bbox":bbox or [0,0,10,10]}
    if confidence is not None:
        d["confidence"] = confidence
    return d


def test_perfect_all_four_classes():
    gt = {"a":[box(c) for c in range(4)],"empty":[]}
    pred = {"a":[box(c,.9) for c in range(4)],"empty":[]}
    m = compute_metrics(gt,pred)
    assert m["macro_f1"] == 1
    assert m["mAP50"] == m["mAP50:95"] == 1
    assert m["mae_per_image_class"] == m["mae_total_per_image"] == 0


def test_empty_frame_fp():
    m = compute_metrics({"a":[box()],"empty":[]},{"a":[box(0,.9)],"empty":[box(0,.95)]})
    assert m["per_class"]["apple"]["precision"] == .5
    assert m["mae_per_image_class"] == 1/8
    assert m["mae_total_per_image"] == .5
    assert m["mAP50"] == .5


def test_missed_gt_and_macro_includes_absent_classes():
    m = compute_metrics({"a":[box(),box(bbox=[20,20,30,30])]},{"a":[box(0,.9)]})
    assert m["per_class"]["apple"]["recall"] == .5
    assert m["macro_f1"] == pytest.approx((2/3)/4)
    assert m["mAP50"] == pytest.approx(51/101)  # includes recall=0 and recall=.5


def test_duplicate_box_is_one_tp_one_fp():
    m = compute_metrics({"a":[box()]},{"a":[box(0,.9),box(0,.8)]})
    assert m["per_class"]["apple"]["tp"] == 1
    assert m["per_class"]["apple"]["fp"] == 1
    assert m["mAP50"] == 1  # lower confidence duplicate cannot reduce full-recall interpolated AP


def test_ap_independent_of_operating_confidence():
    gt, pred = {"a":[box()]}, {"a":[box(0,.1)]}
    low, high = compute_metrics(gt,pred,.05),compute_metrics(gt,pred,.35)
    assert low["mAP50"] == high["mAP50"] == 1
    assert low["per_class"]["apple"]["f1"] == 1
    assert high["per_class"]["apple"]["f1"] == 0


def test_iou_sweep_and_no_ground_truth():
    m = compute_metrics({"a":[box()]},{"a":[box(0,.9,[0,0,10,6])]})
    assert m["mAP50"] == 1
    assert m["mAP50:95"] == pytest.approx(.3)
    empty = compute_metrics({"a":[]},{"a":[]})
    assert empty["mAP50"] is None and empty["macro_f1"] == 0


def test_ap_uses_envelope_and_maxdets_100():
    assert average_precision([(.9,False),(.8,True)],1)==.5
    preds = [box(0,1-i*.001,[20,20,30,30]) for i in range(100)]+[box(0,.1)]
    m = compute_metrics({"a":[box()]},{"a":preds})
    assert m["mAP50"]==0


def test_same_total_can_hide_per_class_count_error():
    m = compute_metrics({"a":[box(0)]},{"a":[box(1,.9)]})
    assert m["mae_total_per_image"]==0
    assert m["mae_per_image_class"]==.5


def test_missing_prediction_frame_rejected():
    with pytest.raises(ValueError):
        compute_metrics({"empty":[]},{})

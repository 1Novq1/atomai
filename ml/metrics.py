"""COCO bbox AP for ordinary YOLO boxes: area=all, no crowd/ignore, maxDets=100.

101 recall samples, precision envelope, stable confidence sorting, greedy 1:1
matching per image/category. Categories without GT are excluded from AP (COCO).
Macro F1 always includes all FOUR classes, including absent ones with F1=0.
"""
from __future__ import annotations

import numpy as np
from app.config import CANONICAL_CLASSES, DEFAULT_CONF, IOU_THRESHOLD


def iou(a, b):
    intersection = max(0, min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union > 0 else 0.0


def match(gt, pred, threshold):
    used, flags = set(), []
    for p in sorted(pred, key=lambda p: -p["confidence"]):
        best, best_iou = None, min(threshold, 1-1e-10)
        for index, g in enumerate(gt):
            overlap = iou(p["bbox"], g["bbox"])
            if index not in used and overlap >= best_iou:
                best, best_iou = index, overlap
        flags.append((p["confidence"], best is not None))
        if best is not None:
            used.add(best)
    return flags


def average_precision(flags, n_gt):
    if n_gt == 0:
        return None
    if not flags:
        return 0.0
    flags = sorted(flags, key=lambda x: -x[0])  # stable ties as COCO mergesort
    tp = np.cumsum([int(flag) for _, flag in flags])
    precision = tp / np.arange(1, len(flags)+1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    recall = tp/n_gt
    indices = np.searchsorted(recall, np.linspace(0,1,101), side="left")
    samples = [precision[i] if i < len(precision) else 0 for i in indices]
    return float(np.mean(samples))


def compute_metrics(ground_truth, predictions, conf=DEFAULT_CONF, threshold=IOU_THRESHOLD):
    """Inputs: dict[image_id, list[{'class_id', 'bbox', 'confidence' (pred only)}]]."""
    if not ground_truth:
        raise ValueError("Empty evaluation set")
    if set(ground_truth) != set(predictions):
        raise ValueError("Predictions must include every image, including empty frames")
    per_class, ap, errors, total_errors = {}, [], [], []
    for cls, name in enumerate(CANONICAL_CLASSES):
        flags, n_gt, ap_by_iou = [], 0, []
        for image in sorted(ground_truth):
            gt = [g for g in ground_truth[image] if g["class_id"] == cls]
            pred = [p for p in predictions[image] if p["class_id"] == cls and p["confidence"] >= conf]
            n_gt += len(gt)
            flags.extend(match(gt,pred,threshold))
            errors.append(abs(len(gt)-len(pred)))
        tp = sum(flag for _, flag in flags)
        fp, fn = len(flags)-tp, n_gt-tp
        precision = tp/(tp+fp) if tp+fp else 0.0
        recall = tp/n_gt if n_gt else 0.0
        f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
        for iou_threshold in np.linspace(.5,.95,10):
            ap_flags = []
            for image in sorted(ground_truth):
                gt = [g for g in ground_truth[image] if g["class_id"] == cls]
                pred = sorted((p for p in predictions[image] if p["class_id"] == cls), key=lambda p:-p["confidence"])[:100]
                ap_flags.extend(match(gt,pred,float(iou_threshold)))
            ap_by_iou.append(average_precision(ap_flags,n_gt))
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn,
                           "gt": n_gt, "ap50": ap_by_iou[0]}
        if n_gt:
            ap.append(ap_by_iou)
    for image, gt in ground_truth.items():
        total_errors.append(abs(len(gt)-sum(p["confidence"] >= conf for p in predictions[image])))
    return {"conf":conf, "matching_iou":threshold, "per_class":per_class,
            "macro_f1":sum(c["f1"] for c in per_class.values())/4,
            "mAP50": float(np.mean([a[0] for a in ap])) if ap else None,
            "mAP50:95":float(np.mean(ap)) if ap else None,
            "ap_classes_with_gt":len(ap), "mae_per_image_class":float(np.mean(errors)),
            "mae_total_per_image":float(np.mean(total_errors)), "images":len(ground_truth)}

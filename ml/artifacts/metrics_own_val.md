| Class | Precision | Recall | F1 | AP50 |
|---|---:|---:|---:|---:|
| apple | 0.945946 | 0.843373 | 0.891720 | 0.951035 |
| banana | 0.909091 | 0.731707 | 0.810811 | 0.781479 |
| pear | 0.893204 | 0.968421 | 0.929293 | 0.990781 |
| orange | 1.000000 | 0.976744 | 0.988235 | 0.970297 |

| Metric | Value |
|---|---:|
| mAP50 | 0.9233977373768455 |
| mAP50:95 | 0.7769546732043378 |
| macro_f1 | 0.9050146948610793 |
| mae_per_image_class | 0.10112359550561797 |
| mae_total_per_image | 0.29213483146067415 |
| conf | 0.55 |
| matching_iou | 0.5 |
| images | 89 |
| mean_inference_ms | 186.07485055886838 |

MAE image/class = sum(|pred[i,c]-GT[i,c]|)/(N*4).
MAE total = sum(|sum_c pred[i,c]-sum_c GT[i,c]|)/N.
AP: conf >= 0.001, 101 recall points, IoU=.50:.05:.95, maxDets=100 per image/category; no crowd/ignore.
AP omits categories without GT; Macro F1 averages all four classes.
Timing includes RGB/letterbox inference and NMS, excludes file loading/model load/warmup.

Hardware and inference configuration:
```json
{
  "platform": "Windows-11-10.0.26300-SP0",
  "python": "3.12.0",
  "cpu": "Intel64 Family 6 Model 204 Stepping 3, GenuineIntel",
  "logical_cpus": 8,
  "ram_gb": 15.49,
  "cuda": false,
  "mps": false,
  "gpus": [],
  "xpu_devices": [],
  "versions": {
    "ultralytics": "8.3.253",
    "torch": "2.7.1",
    "torchvision": "0.22.1",
    "pillow": "11.1.0",
    "numpy": "2.1.3"
  }
}
{
  "conf": 0.55,
  "nms_iou": 0.5,
  "imgsz": 640,
  "device": "cpu",
  "preprocessing": "Pillow:EXIF-transpose,RGB;Ultralytics:letterbox",
  "class_names": [
    "apple",
    "banana",
    "pear",
    "orange"
  ],
  "max_det": 300,
  "augment": false,
  "half": false,
  "rect": true,
  "ap_conf": 0.001
}
```

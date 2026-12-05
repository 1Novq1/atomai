"""COCO prelabels for manual review. Pears MUST be annotated manually."""
import argparse
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ml.common import images_in, probability, read_image

COCO_TO_YOLO = {47:0,46:1,49:3}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images-dir",type=Path,required=True)
    p.add_argument("--model",default="yolo11x.pt")
    p.add_argument("--conf",type=probability,default=.25)
    p.add_argument("--output-dir",type=Path,default=Path("runs/prelabels"))
    args = p.parse_args()
    from ultralytics import YOLO
    paths = images_in(args.images_dir)
    targets = [args.output_dir/path.relative_to(args.images_dir).with_suffix(".txt") for path in paths]
    if any(p.exists() for p in targets):
        raise FileExistsError("Refusing to overwrite labels; choose a new output directory")
    model = YOLO(args.model)
    if any(model.names.get(k) != name for k,name in ((47,"apple"),(46,"banana"),(49,"orange"))):
        raise ValueError("Prelabel model must use COCO class IDs")
    for path, target in zip(paths,targets):
        image = read_image(path)
        result = model.predict(image,conf=args.conf,classes=list(COCO_TO_YOLO),verbose=False)[0]
        rows = []
        for cls, box in zip(result.boxes.cls.tolist(),result.boxes.xywhn.tolist()):
            rows.append(str(COCO_TO_YOLO[int(cls)])+" "+" ".join(f"{v:.8f}" for v in box))
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text("\n".join(rows)+( "\n" if rows else ""),encoding="utf-8")
    print(f"Prelabelled {len(paths)} images. Review ALL labels, add pears, remove screens/packaging/mandarins/lemons.")


if __name__ == "__main__":
    main()

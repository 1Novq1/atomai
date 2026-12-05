import contextlib
import io
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ml.metrics import compute_metrics

rng=np.random.default_rng(42)
max_error=0
with contextlib.redirect_stdout(io.StringIO()):
    for case in range(40):
        coco=COCO()
        coco.dataset={'info':{},'images':[{'id':i} for i in range(6)],
                      'categories':[{'id':i,'name':str(i)} for i in range(4)],'annotations':[]}
        gt={str(i):[] for i in range(6)};pred={str(i):[] for i in range(6)};detections=[]
        for i in range(6):
            for c in range(4):
                for _ in range(rng.integers(0,5)):
                    x,y=rng.uniform(0,80,2);w,h=rng.uniform(5,20,2)
                    bbox=[x,y,x+w,y+h]
                    gt[str(i)].append({'class_id':c,'bbox':bbox})
                    coco.dataset['annotations'].append({'id':len(coco.dataset['annotations'])+1,
                        'image_id':i,'category_id':c,'bbox':[x,y,w,h],'area':w*h,'iscrowd':0})
                    for _ in range(rng.integers(0,3)):
                        dx,dy=rng.uniform(-3,3,2)
                        box=[x+dx,y+dy,x+w+dx,y+h+dy]
                        score=round(float(rng.random()),1)  # deliberately create ties
                        pred[str(i)].append({'class_id':c,'bbox':box,'confidence':score})
                        detections.append({'image_id':i,'category_id':c,'bbox':[x+dx,y+dy,w,h],'score':score})
                if rng.random()<.5:
                    pred[str(i)].append({'class_id':c,'bbox':[80,80,90,90],'confidence':.95})
                    detections.append({'image_id':i,'category_id':c,'bbox':[80,80,10,10],'score':.95})
        coco.createIndex()
        coco_dt=coco.loadRes(detections)
        evaluator=COCOeval(coco,coco_dt,'bbox')
        evaluator.evaluate();evaluator.accumulate();evaluator.summarize()
        ours=compute_metrics(gt,pred)
        error=max(abs(evaluator.stats[0]-ours['mAP50:95']),abs(evaluator.stats[1]-ours['mAP50']))
        max_error=max(max_error,error)
        assert error<1e-12,(case,error,evaluator.stats,ours)
print(f'COCO parity: 40 seeded mixed scenes, ties/duplicates/misses/empty frames; max absolute AP difference {max_error:.3g}')

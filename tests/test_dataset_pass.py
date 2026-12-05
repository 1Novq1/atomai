import csv
import numpy as np
from PIL import Image
from ml.validate_dataset import validate_dataset


def test_all_own_minima_can_pass_and_series_leaks_fail(tmp_path):
    rng=np.random.default_rng(42)
    rows=[]
    for split,total,negatives in [('train',165,30),('val',55,10)]:
        (tmp_path/f'images/{split}').mkdir(parents=True)
        (tmp_path/f'labels/{split}').mkdir(parents=True)
        for i in range(total):
            image=f'images/{split}/{i}.png'
            Image.fromarray(rng.integers(0,256,(24,24,3),dtype=np.uint8)).save(tmp_path/image)
            labels='' if i<negatives else '\n'.join(f'{c} .5 .5 .5 .5' for c in range(4))
            (tmp_path/f'labels/{split}/{i}.txt').write_text(labels)
            rows.append(dict(image=image,split=split,source='own',series_id=f'{split}-{i}',original_id=f'{split}-{i}',eligible='1'))
    def write_manifest():
        with (tmp_path/'provenance.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    write_manifest()
    result=validate_dataset(tmp_path)
    assert result['pass'],result['errors']
    assert result['stats']['train']['own']['photos']==165
    rows[-1]['series_id']=rows[0]['series_id']
    write_manifest()
    result=validate_dataset(tmp_path)
    assert not result['pass']
    assert any('series crosses' in e for e in result['errors'])

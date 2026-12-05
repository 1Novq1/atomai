from copy import deepcopy

import pytest

from ml.prepare_warmstart import COCO_ROWS, NAMES, adapt_classifier
from ml.train import checkpoint_trainer


def test_yolo11n_preserves_coco_classifier_and_training_architecture():
    torch = pytest.importorskip("torch")
    ultralytics = pytest.importorskip("ultralytics")
    source = ultralytics.YOLO("yolo11n.yaml").model.cpu()
    source.names = {i: str(i) for i in range(80)}
    source.names.update({row: NAMES[target] for target, row in COCO_ROWS.items()})
    adapted = adapt_classifier(deepcopy(source))
    assert adapted.names == NAMES
    for original, new in zip(source.model[-1].cv3, adapted.model[-1].cv3):
        assert original[-1].in_channels == new[-1].in_channels
        for target, row in COCO_ROWS.items():
            assert torch.equal(new[-1].weight[target], original[-1].weight[row])
            assert torch.equal(new[-1].bias[target], original[-1].bias[row])

    cls = checkpoint_trainer()
    trainer = cls.__new__(cls)
    trainer.data = {"nc": 4, "channels": 3}
    transferred = trainer.get_model(weights=adapted)
    assert transferred is not adapted
    assert transferred.state_dict().keys() == adapted.state_dict().keys()
    for key, value in transferred.state_dict().items():
        assert torch.equal(value, adapted.state_dict()[key]), key

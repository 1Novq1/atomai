from datetime import datetime, timezone
from types import SimpleNamespace
import pytest
from ml.train import deadline_callback
from ml.train_xpu_series import completed_stage_a


def test_deadline_stops_between_batches_with_finalization_reserve():
    trainer = SimpleNamespace(stop=False)
    current = [datetime(2026, 12, 5, 17, 13, 59, tzinfo=timezone.utc)]
    callback = deadline_callback('2026-12-05T20:15:00+03:00', clock=lambda: current[0])
    callback(trainer)
    assert trainer.stop is False
    current[0] = datetime(2026, 12, 5, 17, 14, tzinfo=timezone.utc)
    callback(trainer)
    assert trainer.stop is True
    assert trainer.fruit_deadline_reached is True


def test_deadline_requires_explicit_timezone():
    with pytest.raises(ValueError, match='timezone'):
        deadline_callback('2026-12-05T20:15:00')


def test_resume_reuses_only_the_evaluated_stage_a_weights(tmp_path):
    import json
    import hashlib
    weights = tmp_path/'training/yolo11m_a/weights/best.pt'
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b'stage A fixture')
    report = dict(split='own_holdout', holdout_sha256='same holdout', conf=.2,
                  weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    for folder in ('warmstart_eval', 'stage_a_eval'):
        target = tmp_path/folder/'yolo11m/metrics.json'
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(report))
    assert completed_stage_a(tmp_path, 'yolo11m')[0] == weights
    weights.write_bytes(b'other checkpoint')
    with pytest.raises(ValueError, match='do not match'):
        completed_stage_a(tmp_path, 'yolo11m')

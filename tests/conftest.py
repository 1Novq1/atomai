import os
import sys
from pathlib import Path

import pytest

# Изолированная папка данных и без предзагрузки модели — до импорта app.*
_TMP = Path(__file__).parent / ".tmp_data"
os.environ["FRUIT_DATA_DIR"] = str(_TMP)
os.environ["FRUIT_PRELOAD_MODEL"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session", autouse=True)
def _cleanup():
    yield
    import shutil
    shutil.rmtree(_TMP, ignore_errors=True)

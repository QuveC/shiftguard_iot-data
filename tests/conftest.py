import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(1, os.path.join(ROOT, "app"))

from helpers import make_config, make_explainer


@pytest.fixture
def cfg(tmp_path):
    return make_config(tmp_path)


@pytest.fixture
def store(cfg):
    from storage import Store

    db = Store(cfg["storage"]["database"])
    yield db
    db.close()


@pytest.fixture(scope="session")
def explainer():
    return make_explainer()

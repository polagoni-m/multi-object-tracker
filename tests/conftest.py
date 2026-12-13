"""Shared fixtures for the tracker tests.

The detector wraps ``ultralytics.YOLO``. CI must not download model weights,
so tests that touch ``src.detector`` or ``src.main`` install a small stand-in
``ultralytics`` module that returns scripted detections.
"""

import importlib
import sys
import types

import pytest
from helpers import FakeYOLO


@pytest.fixture
def fake_ultralytics(monkeypatch):
    """Install the fake ``ultralytics`` module and return the FakeYOLO class."""
    module = types.ModuleType("ultralytics")
    module.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    FakeYOLO.script = []
    FakeYOLO.loaded_paths = []

    # Make sure src.detector / src.main bind to the fake, not a cached real module.
    for name in ("src.detector", "src.main"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield FakeYOLO
    for name in ("src.detector", "src.main"):
        sys.modules.pop(name, None)


@pytest.fixture
def detector_module(fake_ultralytics):
    return importlib.import_module("src.detector")

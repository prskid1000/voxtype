"""mem_lock: finds the models inside a backend wrapper and locks their CPU weights in RAM."""
import os

import pytest
import torch

from voxtype import mem_lock


class _Pipeline:  # stands in for KPipeline / a transformers pipeline: the model sits one level down
    def __init__(self) -> None:
        self.model = torch.nn.Linear(512, 512)
        self.voices = {"a": torch.zeros(4)}


class _Backend:
    def __init__(self) -> None:
        self._model = _Pipeline()
        self.name = "x"


def test_find_modules_reaches_nested_model():
    be = _Backend()
    mods = mem_lock.find_modules(be)
    assert mods == [be._model.model]


def test_regions_dedupe_and_skip_empty():
    m = torch.nn.Linear(256, 256)
    regions = mem_lock._regions([m, m])
    assert len(regions) == 2                      # weight + bias, counted once
    assert sum(n for _, n in regions) == (256 * 256 + 256) * 4


@pytest.mark.skipif(os.name != "nt", reason="VirtualLock is Windows-only")
def test_lock_and_release_roundtrip(monkeypatch):
    monkeypatch.setenv("VOXTYPE_LOCK_MEMORY", "1")
    monkeypatch.setattr(mem_lock, "MIN_FREE_GB", 0)
    be = _Backend()
    lk = mem_lock.lock_backend(be)
    assert lk.bytes == sum(n for _, n in mem_lock._regions([be._model.model]))
    assert lk.regions
    lk.release()
    assert lk.bytes == 0 and not lk.regions
    lk.release()                                   # idempotent


def test_disabled_by_env(monkeypatch):
    monkeypatch.setenv("VOXTYPE_LOCK_MEMORY", "0")
    lk = mem_lock.lock_backend(_Backend())
    assert lk.bytes == 0


def test_skipped_when_ram_short(monkeypatch):
    monkeypatch.setenv("VOXTYPE_LOCK_MEMORY", "1")
    monkeypatch.setattr(mem_lock, "_available_bytes", lambda: 1 << 30)
    lk = mem_lock.lock_backend(_Backend())
    assert lk.bytes == 0


def test_gpu_or_no_model_is_noop(monkeypatch):
    monkeypatch.setenv("VOXTYPE_LOCK_MEMORY", "1")
    assert mem_lock.lock_backend(None).bytes == 0
    assert mem_lock.lock_backend(object()).bytes == 0

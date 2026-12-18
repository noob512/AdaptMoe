# SPDX-License-Identifier: Apache-2.0
"""Control transfer between background and serving streams without a GPU."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.v1.worker.shared_hbm_runtime import Layer, SharedHBMRuntime, _LayerRestore


@pytest.fixture
def events(monkeypatch):
    log = []
    event = NS(
        ready=False,
        record=lambda s: setattr(event, "ready", False),
        query=lambda: event.ready,
    )
    stream = NS(
        wait_event=lambda e: log.append("wait"),
        synchronize=lambda: log.append("drain"),
    )
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "Event", lambda: event)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    return event, log


def rows_for(log):
    return [
        NS(pending=n, restored=0, restore_weights=lambda i=i: log.append(i))
        for i, n in enumerate([3, 3, 2, 2, 1, 0])
    ]


def test_remote_defers_and_advances_only_one_completed_batch(events):
    event, log = events
    rows = rows_for(log)
    bg = _LayerRestore(rows, 2)
    bg.start()
    bg.advance(False)
    assert log == [0, 1] and sum(r.restored for r in rows) == 0
    for expected in (6, 10, 11):
        event.ready = True
        bg.advance(False)
        assert sum(r.restored for r in rows) == expected
    bg.advance(True)
    assert log == list(range(5))


def test_copy_joins_inflight_then_owns_unsent_suffix(events):
    event, log = events
    rows = rows_for(log)
    bg = _LayerRestore(rows, 2)
    bg.start()
    event.ready = True
    bg.advance(False)
    bg.advance(True)
    assert log == [0, 1, 2, 3, "wait"]
    assert [r.restored for r in rows] == [3, 3, 2, 2, 0, 0]
    bg.advance(False)
    assert log[-1] == "wait"


def test_sync_failure_does_not_publish(events):
    _, log = events
    rt = SharedHBMRuntime([range(24)] * 26, restore_mode="sync")
    rt.rows = rows_for(log)

    def failed():
        raise RuntimeError("copy failed")

    rt.rows[2].restore_weights = failed
    with pytest.raises(RuntimeError, match="copy failed"):
        rt._start_restore()
    assert all(r.restored == 0 for r in rt.rows)


def test_async_drain_before_release(events):
    _, log = events
    with SharedHBMRuntime([range(24)] * 26, restore_mode="async") as rt:
        rt.rows = rows_for(log)
        rt.callback(log.append, "release")
        rt._start_restore()
    assert log == [0, 1, 2, 3, "drain", "release"]


def test_weight_suffix():
    row = Layer.__new__(Layer)
    row.pending = 2
    row.host = torch.arange(12).view(4, 3)
    row.spans = [torch.zeros_like(row.host[:2])]
    row.restored = 0
    row.restore_weights()
    assert torch.equal(row.dest, row.host[2:])


@pytest.mark.parametrize("opts", [
    {"restore_mode": "bad"}, {"restore_batch_layers": 0},
    {"restore_batch_layers": 27}, {"restore_batch_layers": 1.5},
])
def test_invalid_config(opts):
    with pytest.raises(ValueError):
        SharedHBMRuntime([range(24)] * 26, **opts)

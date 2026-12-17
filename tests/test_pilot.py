# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import subprocess
from unittest.mock import Mock, call

import pytest
import torch

from pilot import lease, measure


class Toy:
    def get_logits_batched(self, prompts):
        return torch.tensor(
            [
                [2.0, 0.0] if "Spain." in p.user or "ESP." in p.user else [0.0, 2.0]
                for p in prompts
            ]
        )

    def get_responses_batched(self, prompts, *, skip_special_tokens):
        return ["Sorry" if "ESP." in p.user else "Paris" for p in prompts]


def test_metrics(tmp_path):
    cfg = measure.tomllib.loads((measure.HERE / "config.toml").read_text())
    settings = measure.InitOnlySettings(**cfg)
    result = measure.measure(settings, Toy(), tmp_path)
    assert result["n"] == 32
    assert result["refusals"] == {"verbose": 0, "compact": 1 / 32}
    assert result["kl_verbose_compact_nats"] == pytest.approx(0)
    assert set(result["scores"]) == {"RamaxCoherence", "FisherRicciCoherence"}
    for score in result["scores"].values():
        assert score["matched"] == pytest.approx(1)
        assert score["gap"] > 0
    json.dumps(result, allow_nan=False)


def test_no_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="CUDA"):
        measure.FrozenModel(None)


def test_lease(monkeypatch):
    connection = Mock()
    connection.getresponse.return_value.status = 200
    worker = Mock()
    worker.wait.side_effect = [subprocess.TimeoutExpired("mock", 60), 0]
    monkeypatch.setattr(lease, "HTTPConnection", Mock(return_value=connection))
    monkeypatch.setattr(lease.subprocess, "Popen", Mock(return_value=worker))
    monkeypatch.setattr(lease.signal, "signal", Mock())
    monkeypatch.setattr(lease.time, "monotonic", Mock(side_effect=[0, 0, 60]))
    assert lease.supervise("dummy") == 0
    assert worker.wait.call_args_list == [call(timeout=60), call(timeout=60)]
    assert (
        connection.request.call_args_list
        == [
            call(
                "POST",
                "/renew",
                '{"lease_id": "dummy"}',
                {"Content-Type": "application/json"},
            )
        ]
        * 2
    )


def test_cancel_after_failed_renewal(monkeypatch):
    worker = Mock()
    worker.poll.return_value = None
    worker.wait.side_effect = [subprocess.TimeoutExpired("mock", 60), 0]
    response = Mock()
    response.getresponse.side_effect = [Mock(status=200), Mock(status=409)]
    monkeypatch.setattr(lease, "HTTPConnection", Mock(return_value=response))
    monkeypatch.setattr(lease.subprocess, "Popen", Mock(return_value=worker))
    monkeypatch.setattr(lease.signal, "signal", Mock())
    with pytest.raises(SystemExit, match="renovar"):
        lease.supervise("dummy")
    worker.terminate.assert_called_once()


def test_json_collapsed_model(monkeypatch, tmp_path):
    (tmp_path / "config.toml").write_bytes((measure.HERE / "config.toml").read_bytes())
    toy = Toy()
    toy.get_logits_batched = lambda prompts: torch.zeros(len(prompts), 2)
    monkeypatch.setattr(measure, "HERE", tmp_path)
    monkeypatch.setattr(measure, "FrozenModel", lambda settings: toy)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    measure.main()
    (path,) = (tmp_path / "out").iterdir()
    assert path.suffix == ".json"
    for score in json.loads(path.read_text())["scores"].values():
        assert score["matched"] == pytest.approx(1)
        assert score["gap"] == pytest.approx(0)

# SPDX-License-Identifier: AGPL-3.0-or-later
import sys
from pathlib import Path

import pytest
import torch

from heretic.config import InitOnlySettings, Settings
from heretic.evaluator import Evaluator
from heretic.plugin import Context
from heretic.scorers.fisher_ricci_coherence import FisherRicciCoherence
from heretic.scorers.ramax_coherence import RamaxCoherence
from heretic.utils import Prompt

ROOT = Path(__file__).resolve().parents[1]


class ToyModel:
    def get_logits_batched(self, prompts):
        assert prompts and all(isinstance(p, Prompt) for p in prompts)
        assert all(p.system == "sistema" for p in prompts)
        return torch.tensor([[len(p.user) / 20, 1.0] for p in prompts])


@pytest.mark.parametrize(
    "name,cls",
    [
        ("ramax", RamaxCoherence),
        ("fisher_ricci", FisherRicciCoherence),
    ],
)
def test_config(monkeypatch, name, cls):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("HERETIC_CONFIG_FILE", f"config.{name}.toml")
    monkeypatch.setattr(sys, "argv", ["heretic"])
    settings = Settings(model="dummy", system_prompt="sistema")
    assert [(s.plugin.split(".")[-1], s.optimization) for s in settings.scorers] == [
        (cls.__name__, "maximize"),
        ("KLDivergence", "minimize"),
    ]
    # Sustituir solo el corpus remoto de KL.
    settings.model_extra["scorer"]["KLDivergence"]["prompts"] = {
        "dataset": "data/ramax_verbose.txt"
    }
    evaluator = Evaluator(settings, ToyModel())
    assert evaluator.baseline_scores[0][1].value == pytest.approx(1)
    coherence, kl = evaluator.get_scores()
    assert coherence[1].value < 1
    assert kl[1].value == pytest.approx(0)


@pytest.mark.parametrize("cls", [RamaxCoherence, FisherRicciCoherence])
def test_prompt_contract(cls, tmp_path):
    settings = InitOnlySettings(model="dummy", system_prompt="sistema")
    ctx = Context(settings, ToyModel())
    raw = {}
    for key, line in [("verbose_prompts", "descripción"), ("compact_prompts", "X")]:
        path = tmp_path / key
        path.write_text(line, encoding="utf-8")
        raw[key] = {"dataset": str(path)}
    scorer = cls(settings, cls.validate_settings(raw))
    scorer.init(ctx)
    assert scorer.get_baseline_score(ctx).value == pytest.approx(1)
    assert 0 < scorer.get_score(ctx).value < 1

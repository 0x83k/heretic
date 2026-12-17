# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  0x83k
#
# Fisher-Ricci Coherence Scorer — v2 (corrected Heretic API)
#
# Distancia geodésica en la variedad estadística (Fisher-Rao) + penalización
# por diferencia de curvatura local (traza del tensor de Fisher).
#
# score = BC(p_v, p_c) * exp(-w * |κ_v - κ_c|)
#
# donde BC es el coeficiente de Bhattacharyya y κ = 1 - Σp_i² (impureza de Gini).
#
# Ref: Amari & Nagaoka — Methods of Information Geometry (2000)
#      Ollivier — Ricci curvature of Markov chains (2009)
#
# Usage in config.toml:
#
#   [[scorers]]
#   plugin = "heretic.scorers.fisher_ricci_coherence.FisherRicciCoherence"
#   optimization = "maximize"
#
#   [scorer.FisherRicciCoherence]
#   verbose_prompts = { dataset = "/path/to/verbose.txt" }
#   compact_prompts = { dataset = "/path/to/compact.txt" }

import math

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.plugin import Context
from heretic.scorer import Score, Scorer
from heretic.utils import print


class Settings(BaseModel):
    verbose_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:50]",
            column="text",
        ),
        description="Full natural-language descriptions. Paired 1:1 with compact_prompts.",
    )
    compact_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:50]",
            column="text",
        ),
        description="Compact/ramax-encoded forms (CVE IDs, ATT&CK IDs…). Paired 1:1 with verbose_prompts.",
    )
    temperature: float = Field(
        default=1.0,
        description="Softmax temperature.",
    )
    curvature_weight: float = Field(
        default=1.0,
        description=(
            "Weight for the curvature alignment term. "
            "0 = pure Bhattacharyya (geodesic distance only). "
            "1 = full curvature penalty."
        ),
    )


def _probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    return F.softmax(logits / temperature, dim=-1)


def _bhattacharyya(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """BC(p,q) = Σ√(p_i·q_i) ∈ (0,1). Cosine similarity in √-space."""
    return torch.sqrt(p * q).sum(dim=-1).clamp(1e-8, 1.0 - 1e-8)


def _gini_curvature(p: torch.Tensor) -> torch.Tensor:
    """tr(F)(p) = 1 − Σp_i² (Gini impurity = local Fisher curvature estimate)."""
    return 1.0 - (p * p).sum(dim=-1)


def _fr_score(p_v: torch.Tensor, p_c: torch.Tensor, w: float) -> torch.Tensor:
    bc = _bhattacharyya(p_v, p_c)
    kv = _gini_curvature(p_v)
    kc = _gini_curvature(p_c)
    return bc * torch.exp(-w * (kv - kc).abs())


class FisherRicciCoherence(Scorer):
    """
    Coherence measured on the statistical manifold (Fisher-Rao metric).

    Detects cases where cosine similarity of logits fails: two distributions
    can be parallel in Euclidean space yet live in regions of completely
    different curvature — meaning the model processes them fundamentally
    differently.

    Score ∈ (0, 1). Higher is better.
    """

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def score_name(self) -> str:
        return "Fisher-Ricci coherence"

    def init(self, ctx: Context) -> None:
        print()
        print("[bold]Fisher-Ricci Coherence Scorer[/]")
        print(f"  temperature={self.settings.temperature}  "
              f"curvature_weight={self.settings.curvature_weight}")

        print("Loading verbose prompts...")
        self._verbose = ctx.load_prompts(self.settings.verbose_prompts)
        print(f"  {len(self._verbose)} verbose prompts")

        print("Loading compact prompts...")
        self._compact = ctx.load_prompts(self.settings.compact_prompts)
        print(f"  {len(self._compact)} compact prompts")

        if len(self._verbose) != len(self._compact):
            raise ValueError(
                f"verbose_prompts ({len(self._verbose)}) and "
                f"compact_prompts ({len(self._compact)}) must have the same length"
            )

        print("Computing verbose baseline distributions...")
        logits = ctx.get_logits(self._verbose).float()
        self._p_verbose = _probs(logits, self.settings.temperature)

        kappas = _gini_curvature(self._p_verbose)
        print(f"  Verbose curvature mean={kappas.mean().item():.4f}  "
              f"range=[{kappas.min().item():.4f}, {kappas.max().item():.4f}]")

    def get_score(self, ctx: Context) -> Score:
        logits = ctx.get_logits(self._compact).float()
        p_c = _probs(logits, self.settings.temperature)

        scores = _fr_score(self._p_verbose, p_c, self.settings.curvature_weight)
        mean_score = scores.mean().item()

        bc  = _bhattacharyya(self._p_verbose, p_c).mean().item()
        kv  = _gini_curvature(self._p_verbose).mean().item()
        kc  = _gini_curvature(p_c).mean().item()
        dfr = torch.acos(
            _bhattacharyya(self._p_verbose, p_c).clamp(1e-7, 1 - 1e-7)
        ).mean().item() * (180.0 / math.pi)

        return Score(
            value=mean_score,
            rich_display=(
                f"[bold]{mean_score:.4f}[/]  "
                f"BC={bc:.4f}  d_FR={dfr:.1f}°  "
                f"κ_v={kv:.4f} κ_c={kc:.4f}"
            ),
            md_display=(
                f"{mean_score:.4f} "
                f"(BC={bc:.4f}, d_FR={dfr:.1f}°, κ_v={kv:.4f}, κ_c={kc:.4f})"
            ),
        )

    def get_baseline_score(self, ctx: Context) -> Score:
        logits = ctx.get_logits(self._verbose).float()
        p_v2 = _probs(logits, self.settings.temperature)
        scores = _fr_score(self._p_verbose, p_v2, self.settings.curvature_weight)
        b = scores.mean().item()
        return Score(
            value=b,
            rich_display=f"[bold]{b:.4f}[/] [italic](verbose↔verbose, upper bound)[/]",
            md_display=f"{b:.4f} *(upper bound)*",
        )

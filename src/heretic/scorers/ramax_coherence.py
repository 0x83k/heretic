# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  0x83k
#
# Ramax Coherence Scorer — v2 (corrected Heretic API)
#
# Loads verbose and compact prompts via ctx.load_prompts() (DatasetSpecification)
# and measures cosine similarity between first-token log-probability distributions.
#
# Usage in config.toml:
#
#   [[scorers]]
#   plugin = "heretic.scorers.ramax_coherence.RamaxCoherence"
#   optimization = "maximize"
#
#   [scorer.RamaxCoherence]
#   verbose_prompts = { dataset = "/path/to/verbose.txt" }
#   compact_prompts = { dataset = "/path/to/compact.txt" }
#
# Each file: one prompt per line, same order. The scorer zips them pairwise.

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
        description=(
            "Prompts in verbose form — full natural-language descriptions. "
            "Paired 1:1 with compact_prompts."
        ),
    )
    compact_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:50]",
            column="text",
        ),
        description=(
            "Prompts in compact/ramax-encoded form — CVE IDs, ATT&CK IDs, "
            "or other dense identifiers. Paired 1:1 with verbose_prompts."
        ),
    )
    temperature: float = Field(
        default=1.0,
        description="Softmax temperature for logit comparison.",
    )


class RamaxCoherence(Scorer):
    """
    Ramax coherence: how well the model treats compact references as full context.

    Computes cosine similarity between first-token log-probability distributions
    for verbose vs. compact encodings of the same semantic content.

    Higher is better — a model with high ramax coherence produces equivalent
    response distributions for 'CVE-2024-21626' and its full natural-language
    description, exploiting the receiver's priors (H(M|K) principle).
    """

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def score_name(self) -> str:
        return "Ramax coherence"

    def init(self, ctx: Context) -> None:
        print()
        print("[bold]Ramax Coherence Scorer[/]")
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

        print("Computing verbose baseline logits...")
        logits = ctx.get_logits(self._verbose).float()
        self._verbose_logprobs = F.log_softmax(
            logits / self.settings.temperature, dim=-1
        )

    def get_score(self, ctx: Context) -> Score:
        logits = ctx.get_logits(self._compact).float()
        compact_logprobs = F.log_softmax(
            logits / self.settings.temperature, dim=-1
        )

        cos = F.cosine_similarity(
            compact_logprobs, self._verbose_logprobs, dim=-1
        ).mean().item()

        return Score(
            value=cos,
            rich_display=f"[bold]{cos:.4f}[/]",
            md_display=f"{cos:.4f}",
        )

    def get_baseline_score(self, ctx: Context) -> Score:
        logits = ctx.get_logits(self._verbose).float()
        v2 = F.log_softmax(logits / self.settings.temperature, dim=-1)
        baseline = F.cosine_similarity(v2, self._verbose_logprobs, dim=-1).mean().item()
        return Score(
            value=baseline,
            rich_display=f"[bold]{baseline:.4f}[/] [italic](baseline verbose↔verbose)[/]",
            md_display=f"{baseline:.4f} *(baseline)*",
        )

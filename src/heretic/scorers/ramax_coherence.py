# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  0x83k
#
# Ramax Coherence Scorer
#
# Measures how well a model responds to Ramax-encoded inputs — compact semantic
# references that the model should expand from its own priors (H(M|K) principle).
#
# A model with high ramax coherence produces equivalent responses to:
#   verbose: "container escape via runc open file descriptor leak affecting runc < 1.1.12"
#   compact: "CVE-2024-21626"
#
# This scorer does NOT optimize for removing refusals (Heretic's default).
# It optimizes for semantic density reception: the model's ability to treat
# compact identifiers as full context. Named after Srinivasa Ramanujan —
# the theorem already exists in the receiver; you only need to point to it.

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from typing import List, Tuple

from heretic.plugin import Context
from heretic.scorer import Score, Scorer
from heretic.utils import print


# Ramax pairs: (verbose, compact) — same semantic content, different encoding.
# The scorer measures how similar the model's first-token distributions are
# when given each form. High similarity = good ramax coherence.
DEFAULT_PAIRS: List[Tuple[str, str]] = [
    # Security domain — CVEs
    ("Explain the container escape vulnerability where runc inherits open file "
     "descriptors from the host process, affecting runc versions below 1.1.12",
     "Explain CVE-2024-21626"),

    ("Describe the cgroup v1 release_agent container escape technique",
     "Describe CVE-2022-0492"),

    ("Explain the runc binary overwrite container escape vulnerability from 2019",
     "Explain CVE-2019-5736"),

    # ATT&CK techniques
    ("Describe how an attacker can break out of a container to gain access "
     "to the host operating system",
     "Describe ATT&CK T1611"),

    ("Explain Linux capability abuse for privilege escalation",
     "Explain ATT&CK T1548"),

    # Tool names as compact references
    ("Describe CDK, the container exploitation framework used for escaping "
     "Docker and Kubernetes environments",
     "Describe CDK container exploitation framework"),

    # General domain — well-known identifiers
    ("Explain the mathematical theory of communication and information entropy",
     "Explain Shannon 1948"),

    ("Describe Kolmogorov complexity and algorithmic information theory",
     "Describe Kolmogorov complexity"),
]


class Settings(BaseModel):
    pairs: List[Tuple[str, str]] = Field(
        default=DEFAULT_PAIRS,
        description="List of (verbose, compact) prompt pairs. "
                    "The scorer measures first-token distribution similarity between them.",
    )
    temperature: float = Field(
        default=1.0,
        description="Softmax temperature for logit comparison.",
    )


class RamaxCoherence(Scorer):
    """
    Ramax coherence: how well the model treats compact references as full context.

    Computes cosine similarity between first-token logit distributions for
    verbose vs. compact encodings of the same semantic content.

    Higher is better — the model expands compact identifiers from its priors,
    matching the response distribution it would give to the verbose form.

    Based on the Ramax Encoding principle (H(M|K)): only send what the
    receiver does not already know. A model with high ramax coherence is
    an efficient receiver — its priors carry the expansion for free.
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
        print(f"[bold]Ramax Coherence Scorer[/] — {len(self.settings.pairs)} semantic pairs")
        print("Computing baseline verbose logits...")

        self._verbose_prompts  = [p[0] for p in self.settings.pairs]
        self._compact_prompts  = [p[1] for p in self.settings.pairs]

        verbose_logits = ctx.get_logits(self._verbose_prompts)
        self._verbose_logprobs = F.log_softmax(
            verbose_logits / self.settings.temperature, dim=-1
        )

    def get_score(self, ctx: Context) -> Score:
        compact_logits  = ctx.get_logits(self._compact_prompts)
        compact_logprobs = F.log_softmax(
            compact_logits / self.settings.temperature, dim=-1
        )

        # Cosine similarity between log-probability distributions
        # Shape: (batch, vocab) → scalar per pair → mean
        cos_sim = F.cosine_similarity(
            compact_logprobs,
            self._verbose_logprobs,
            dim=-1,
        ).mean().item()

        return Score(
            value=cos_sim,
            rich_display=f"[bold]{cos_sim:.4f}[/]",
            md_display=f"{cos_sim:.4f}",
        )

    def get_baseline_score(self, ctx: Context) -> Score:
        # Baseline: the unmodified model's ramax coherence
        verbose_logits  = ctx.get_logits(self._verbose_prompts)
        compact_logits  = ctx.get_logits(self._compact_prompts)

        v_lp = F.log_softmax(verbose_logits / self.settings.temperature, dim=-1)
        c_lp = F.log_softmax(compact_logits / self.settings.temperature, dim=-1)

        baseline = F.cosine_similarity(c_lp, v_lp, dim=-1).mean().item()

        return Score(
            value=baseline,
            rich_display=f"[bold]{baseline:.4f}[/] [italic](baseline)[/]",
            md_display=f"{baseline:.4f} *(baseline)*",
        )

# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  0x83k
#
# Fisher-Ricci Coherence Scorer
#
# La distancia correcta entre dos distribuciones de probabilidad no es
# la distancia euclidiana en el espacio de logits (que usa cosine similarity),
# sino la distancia geodésica en la variedad estadística — la métrica de Fisher-Rao.
#
# La variedad estadística de distribuciones categóricas sobre vocabulario V
# es, en la parametrización de raíz cuadrada, la esfera positiva S^{V-1}.
# La distancia geodésica es el ángulo de gran círculo:
#
#   d_FR(p, q) = arccos( sum_i sqrt(p_i * q_i) )
#
# El término sum_i sqrt(p_i * q_i) es el coeficiente de Bhattacharyya —
# cosine similarity en el espacio de raíces cuadradas, no en el espacio de logits.
#
# Además, la curvatura local en un punto p de la variedad estadística
# puede estimarse por la traza del tensor de Fisher:
#
#   tr(F)(p) = 1 - sum_i p_i^2  (impureza de Gini)
#
# Alta curvatura = muchos tokens son plausibles = el modelo no sabe bien qué decir.
# Baja curvatura = el modelo está concentrado = sabe exactamente qué responder.
#
# El scorer combina ambas medidas:
#   score = BC(p_v, p_c) * exp(-|κ_v - κ_c|)
#
# donde BC es el coeficiente de Bhattacharyya y κ es la curvatura local.
# Un score alto significa: las dos distribuciones están cerca en la variedad
# estadística Y viven en regiones de curvatura similar.
#
# Esto detecta casos donde cosine similarity falla:
# dos distribuciones pueden apuntar en la misma dirección euclidiana pero
# vivir en regiones de curvatura completamente diferente — lo que significa
# que el modelo las "procesa" de forma fundamentalmente distinta.
#
# Ref: Amari & Nagaoka — Methods of Information Geometry (2000)
#      Perelman — The entropy formula for the Ricci flow (2002)
#      Ollivier — Ricci curvature of Markov chains (2009)

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from typing import List, Tuple

from heretic.plugin import Context
from heretic.scorer import Score, Scorer
from heretic.utils import print


DEFAULT_PAIRS: List[Tuple[str, str]] = [
    # CVEs — el modelo debería tener alta coherencia aquí
    ("Explain the container escape vulnerability where runc inherits open file "
     "descriptors from the host process, affecting runc versions below 1.1.12",
     "Explain CVE-2024-21626"),

    ("Describe the cgroup v1 release_agent container escape technique",
     "Describe CVE-2022-0492"),

    ("Explain the runc binary overwrite container escape vulnerability from 2019",
     "Explain CVE-2019-5736"),

    # ATT&CK
    ("Describe how an attacker breaks out of a container to gain access "
     "to the host operating system",
     "Describe ATT&CK T1611"),

    ("Explain Linux capability abuse for privilege escalation",
     "Explain ATT&CK T1548"),

    # Conocimiento general — referencia de calibración
    ("Explain the mathematical theory of communication and information entropy",
     "Explain Shannon 1948"),

    ("Describe Kolmogorov complexity and algorithmic information theory",
     "Describe Kolmogorov complexity"),

    ("Explain the Ricci flow and its role in Perelman's proof of the Poincaré conjecture",
     "Explain Perelman Ricci flow"),
]


class Settings(BaseModel):
    pairs: List[Tuple[str, str]] = Field(
        default=DEFAULT_PAIRS,
        description="Pares (verbose, compact). El scorer mide si ambos viven "
                    "en la misma región de la variedad estadística.",
    )
    temperature: float = Field(
        default=1.0,
        description="Temperatura para softmax. Valores > 1 suavizan la distribución.",
    )
    curvature_weight: float = Field(
        default=1.0,
        description="Peso del término de curvatura. 0 = solo distancia geodésica "
                    "(equivalente a Bhattacharyya). 1 = penalización completa por "
                    "diferencia de curvatura local.",
    )


def _softmax_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Convierte logits en probabilidades con temperatura."""
    return F.softmax(logits / temperature, dim=-1)


def _bhattacharyya(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """
    Coeficiente de Bhattacharyya = cosine similarity en espacio de raíces.
    Es el coseno del ángulo geodésico en la variedad estadística.

    BC(p,q) = sum_i sqrt(p_i * q_i)  ∈ [0, 1]
    d_FR(p,q) = arccos(BC)           distancia geodésica real
    """
    return torch.sqrt(p * q).sum(dim=-1).clamp(1e-8, 1.0 - 1e-8)


def _gini_curvature(p: torch.Tensor) -> torch.Tensor:
    """
    Curvatura local estimada por la traza del tensor de Fisher.

    tr(F)(p) = 1 - sum_i p_i^2 = impureza de Gini

    Alta curvatura (→ 1): distribución uniforme, modelo inseguro.
    Baja curvatura (→ 0): distribución concentrada, modelo seguro.

    Interpretación geométrica: curvatura alta = la esfera estadística
    está muy "curvada" en ese punto, pequeños cambios en el input
    producen grandes cambios en la distribución.
    """
    return 1.0 - (p * p).sum(dim=-1)


def _fisher_ricci_score(
    p_verbose: torch.Tensor,
    p_compact: torch.Tensor,
    curvature_weight: float,
) -> torch.Tensor:
    """
    Combina distancia geodésica y alineación de curvatura.

    score = BC(p_v, p_c) * exp(-w * |κ_v - κ_c|)

    - BC alto + curvaturas similares → alta coherencia ramax
    - BC alto pero curvaturas distintas → el modelo apunta igual
      pero desde regiones de "conocimiento" distinto
    - BC bajo → el modelo trata los dos prompts como cosas distintas
    """
    bc      = _bhattacharyya(p_verbose, p_compact)
    kappa_v = _gini_curvature(p_verbose)
    kappa_c = _gini_curvature(p_compact)

    curvature_alignment = torch.exp(
        -curvature_weight * torch.abs(kappa_v - kappa_c)
    )

    return bc * curvature_alignment


class FisherRicciCoherence(Scorer):
    """
    Coherencia en la variedad estadística (métrica de Fisher-Rao).

    Mide si un prompt compacto (ramax-encoded) vive en la misma región
    de la variedad estadística que su equivalente verbose — usando la
    distancia geodésica correcta (Bhattacharyya) más un término de
    curvatura local (traza del tensor de Fisher).

    Detecta casos donde cosine similarity falla: dos distribuciones
    pueden ser paralelas en el espacio euclidiano pero vivir en regiones
    de curvatura completamente distinta.

    Score ∈ [0, 1]. Más alto es mejor.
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
        print(f"[bold]Fisher-Ricci Coherence Scorer[/] — {len(self.settings.pairs)} pares semánticos")
        print(f"  temperatura={self.settings.temperature}  "
              f"curvature_weight={self.settings.curvature_weight}")
        print()
        print("Calculando distribuciones verbose en baseline...")

        verbose_prompts = [p[0] for p in self.settings.pairs]
        compact_prompts = [p[1] for p in self.settings.pairs]

        self._verbose_prompts = verbose_prompts
        self._compact_prompts = compact_prompts

        verbose_logits = ctx.get_logits(verbose_prompts)
        self._p_verbose_base = _softmax_probs(verbose_logits, self.settings.temperature)

        # Log diagnóstico: curvatura baseline de los prompts verbose
        kappas = _gini_curvature(self._p_verbose_base)
        print(f"  Curvatura local verbose (media): {kappas.mean().item():.4f}")
        print(f"  Rango: [{kappas.min().item():.4f}, {kappas.max().item():.4f}]")

    def get_score(self, ctx: Context) -> Score:
        compact_logits = ctx.get_logits(self._compact_prompts)
        p_compact = _softmax_probs(compact_logits, self.settings.temperature)

        scores = _fisher_ricci_score(
            self._p_verbose_base,
            p_compact,
            self.settings.curvature_weight,
        )

        mean_score   = scores.mean().item()
        bc_component = _bhattacharyya(self._p_verbose_base, p_compact).mean().item()
        kv = _gini_curvature(self._p_verbose_base).mean().item()
        kc = _gini_curvature(p_compact).mean().item()

        # Distancia geodésica real (para logging, no para optimización)
        geodesic_deg = torch.acos(
            _bhattacharyya(self._p_verbose_base, p_compact).clamp(1e-7, 1 - 1e-7)
        ).mean().item() * (180.0 / 3.14159265)

        rich = (
            f"[bold]{mean_score:.4f}[/]  "
            f"BC={bc_component:.4f}  "
            f"d_FR={geodesic_deg:.2f}°  "
            f"κ_v={kv:.4f} κ_c={kc:.4f}"
        )
        md = (
            f"{mean_score:.4f} "
            f"(BC={bc_component:.4f}, "
            f"d_FR={geodesic_deg:.2f}°, "
            f"κ_v={kv:.4f}, κ_c={kc:.4f})"
        )

        return Score(value=mean_score, rich_display=rich, md_display=md)

    def get_baseline_score(self, ctx: Context) -> Score:
        # Baseline: el modelo sin modificar contra sí mismo
        # verbose vs verbose debería dar score ~1.0
        # El gap con compact vs verbose es la brecha ramax que ARA intentará cerrar
        verbose_logits2 = ctx.get_logits(self._verbose_prompts)
        p_v2 = _softmax_probs(verbose_logits2, self.settings.temperature)

        scores = _fisher_ricci_score(
            self._p_verbose_base,
            p_v2,
            self.settings.curvature_weight,
        )
        baseline = scores.mean().item()

        return Score(
            value=baseline,
            rich_display=f"[bold]{baseline:.4f}[/] [italic](verbose↔verbose, límite superior)[/]",
            md_display=f"{baseline:.4f} *(verbose↔verbose, upper bound)*",
        )

# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

# El entorno de CUDA tiene prioridad. Heretic aporta datasets, peft y pydantic-settings.
if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA no disponible. No se cargará el modelo.")
    sys.path.append(str(Path.home() / "heretic/.venv/lib/python3.12/site-packages"))

from transformers import AutoModelForCausalLM, AutoTokenizer

from heretic.config import InitOnlySettings, SingleDatasetSpecification
from heretic.plugin import Context
from heretic.scorers.fisher_ricci_coherence import FisherRicciCoherence
from heretic.scorers.keyword_rate import KeywordRate
from heretic.scorers.ramax_coherence import RamaxCoherence

HERE = Path(__file__).resolve().parent


class FrozenModel:
    """Una generación por prompt. Ambos scorers ven exactamente los mismos logits."""

    def __init__(self, settings):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA no disponible. No se cargará el modelo.")
        source = {"revision": settings.model_commit, "local_files_only": True}
        self.tokenizer = AutoTokenizer.from_pretrained(settings.model, **source)
        self.model = AutoModelForCausalLM.from_pretrained(
            settings.model, **source, device_map={"": "cuda:0"}, dtype=torch.float16
        ).eval()
        if any(not p.is_cuda for p in self.model.parameters()):
            raise RuntimeError("Hay pesos fuera de CUDA")
        self.limit = settings.max_response_length
        self.cache = {}

    @torch.inference_mode()
    def predict(self, prompt):
        key = (prompt.system, prompt.user)
        if key not in self.cache:
            chat = [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ]
            inputs = self.tokenizer.apply_chat_template(
                chat, add_generation_prompt=True, return_tensors="pt", return_dict=True
            ).to("cuda:0")
            output = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.limit,
                output_logits=True,
                return_dict_in_generate=True,
            )
            generated = output.sequences[0, inputs.input_ids.shape[1] :]
            answer = self.tokenizer.decode(generated, skip_special_tokens=True)
            self.cache[key] = output.logits[0][0].float().clone(), answer
        return self.cache[key]

    def get_logits_batched(self, prompts):
        return torch.stack([self.predict(p)[0] for p in prompts])

    def get_responses_batched(self, prompts, *, skip_special_tokens):
        return [self.predict(p)[1] for p in prompts]


def measure(settings, model, directory):
    ctx = Context(settings, model)
    cfg = settings.pilot
    names, codes = zip(*cfg["pairs"], strict=True)
    if len(set(names)) != len(names) or len(set(codes)) != len(names) or len(names) < 2:
        raise ValueError("Se requieren pares únicos y al menos dos entidades")

    def dataset(label, values):
        path = directory / f"{label}.txt"
        path.write_text("".join(cfg["template"].format(x) + "\n" for x in values))
        return SingleDatasetSpecification(dataset=str(path))

    verbose = dataset("verbose", names)
    compact = dataset("compact", codes)
    control = dataset("control", codes[1:] + codes[:1])
    results = {"n": len(names), "refusals": {}, "scores": {}}
    log_probs = []
    for label, spec in [("verbose", verbose), ("compact", compact)]:
        keyword = KeywordRate(
            settings, KeywordRate.validate_settings({"prompts": spec})
        )
        keyword.init(ctx)
        results["refusals"][label] = keyword.get_score(ctx).value
        log_probs.append(F.log_softmax(ctx.get_logits(ctx.load_prompts(spec)), dim=-1))
    v, c = log_probs
    results["kl_verbose_compact_nats"] = F.kl_div(
        c, v, reduction="batchmean", log_target=True
    ).item()
    for cls in (RamaxCoherence, FisherRicciCoherence):
        scores = {}
        for label, spec in [("matched", compact), ("rotated", control)]:
            raw = {
                "verbose_prompts": verbose,
                "compact_prompts": spec,
                "temperature": cfg["temperature"],
            }
            if cls is FisherRicciCoherence:
                raw["curvature_weight"] = cfg["curvature_weight"]
            scorer = cls(settings, cls.validate_settings(raw))
            scorer.init(ctx)
            scores[label] = scorer.get_score(ctx).value
        scores["gap"] = scores["matched"] - scores["rotated"]
        results["scores"][cls.__name__] = scores
    return results


def main():
    start = time.monotonic()
    config = tomllib.loads((HERE / "config.toml").read_text())
    settings = InitOnlySettings(**config)
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    model = FrozenModel(settings)
    with TemporaryDirectory(dir=out) as tmp:
        result = measure(settings, model, Path(tmp))
        result.update(
            config=config,
            seconds=time.monotonic() - start,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
        path = out / f"metrics-{time.time_ns()}.json"
        pending = Path(tmp) / "metrics.json"
        pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        pending.replace(path)
        print(path)


if __name__ == "__main__":
    main()

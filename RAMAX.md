# ramax-encoding branch

**Amplify the model's ability to hear compressed input.**

Heretic's default removes what the model won't say.
This branch modifies what the model *hears* — specifically, how well it treats
compact semantic references as full context.

## The idea

A model trained on security corpora already knows everything about CVE-2024-21626.
But its first-token distribution when given `Explain CVE-2024-21626` may differ
from `Explain the runc open file descriptor leak container escape`.

That gap is wasted bandwidth. Ramax Encoding (H(M|K) principle) says: only send
what the receiver does not already know. A model with high ramax coherence is an
efficient receiver — compact references activate the same priors as verbose ones.

## New files

- `src/heretic/scorers/ramax_coherence.py` — the scorer
- `config.ramax.toml` — config template

## Usage

```bash
cp config.ramax.toml config.toml
heretic Qwen/Qwen3-4B-Instruct-2507
```

The scorer measures cosine similarity between first-token distributions for
verbose vs. compact encodings of the same semantic content. The modifier (ARA)
steers the model toward higher coherence without drifting general behavior
(KLDivergence co-optimizer acts as a guard).

## Related

- [ramax crate](https://github.com/0x83k/ramax) — Rust implementation of Ramax Encoding
- [crates.io/crates/ramax](https://crates.io/crates/ramax)
- Shannon (1948), H(M|K) = H(M) - I(M;K)

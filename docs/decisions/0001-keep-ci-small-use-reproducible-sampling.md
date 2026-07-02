# Decision 0001: Keep CI Small, Use Reproducible Sampling

## Context

The project needs to show a full machine-translation workflow without turning the repository into a large data dump or requiring long training jobs for every pull request.

## Decision

CI uses `data/toy_parallel.tsv` for fast smoke tests. Larger OPUS-100 en-zh experiments are generated locally with `scripts/prepare_opus100_en_zh.py`, a fixed seed, and recorded checksums.

## Consequences

- Pull requests stay quick and deterministic.
- Experiment results are reproducible when the same archive, sample size, and seed are used.
- README and docs must be careful not to overstate toy-corpus metrics.

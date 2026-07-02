# English-Chinese Neural Machine Translation

## Overview

English-Chinese Neural Machine Translation is a compact PyTorch project with a complete neural translation workflow: parallel-corpus loading, tokenization, vocabulary building, deterministic train/validation/test splitting, Seq2Seq attention, Transformer baseline, training, inference, beam search, BLEU-style evaluation, chrF evaluation, and metrics export.

The included dataset is a tiny synthetic corpus for smoke tests and demos only. It is not intended to produce production-quality translations.

## Motivation

Machine translation projects are useful for demonstrating sequence modeling, attention, batching, evaluation, and reproducible ML workflows. This repository keeps the training data intentionally small so the code can be tested quickly in CI while still showing the full path from raw text to model checkpoint and inference.

## Tech Stack

- Python
- PyTorch
- Seq2Seq with attention
- Transformer encoder-decoder
- Pytest
- GitHub Actions

## Key Features

- TSV parallel-corpus loader.
- English whitespace tokenizer and Chinese token splitter.
- Vocabulary with `<pad>`, `<bos>`, `<eos>`, and `<unk>`.
- Seq2Seq attention model.
- Transformer baseline model.
- Training script with checkpoint export.
- Inference CLI for translating an English sentence with greedy or beam-search decoding.
- BLEU-style and chrF corpus evaluation.
- Metrics JSON export under `runs/.../metrics.json` for reproducible experiment notes.
- OPUS-100 en-zh sampling script with checksum output for bounded local experiments.
- Unit tests and tiny training smoke test.

## Architecture

```mermaid
flowchart LR
    TSV["Parallel TSV corpus"] --> Tokenize["Tokenization"]
    Tokenize --> Vocab["Vocabulary"]
    Vocab --> Dataset["Padded batches"]
    Dataset --> Model["Seq2Seq attention or Transformer"]
    Model --> Checkpoint["Checkpoint"]
    Checkpoint --> Inference["Inference CLI"]
    Checkpoint --> BLEU["BLEU evaluation"]
```

## How to Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python -m nmt.train --data data/toy_parallel.tsv --model seq2seq --epochs 5 --output checkpoints/seq2seq.pt
python -m nmt.infer "the router forwards packets" --checkpoint checkpoints/seq2seq.pt
python -m nmt.evaluate --data data/toy_parallel.tsv --checkpoint checkpoints/seq2seq.pt --beam-size 2
```

Train the Transformer baseline:

```bash
python -m nmt.train --data data/toy_parallel.tsv --model transformer --epochs 5 --output checkpoints/transformer.pt
```

Write reproducible training metrics:

```bash
python -m nmt.train \
  --data data/toy_parallel.tsv \
  --model seq2seq \
  --epochs 3 \
  --output checkpoints/seq2seq.pt \
  --metrics runs/toy-seq2seq/metrics.json
```

Prepare a bounded OPUS-100 en-zh sample locally:

```bash
python scripts/prepare_opus100_en_zh.py --sample-size 2000 --seed 7 --output data/opus100_en_zh_sample.tsv
```

See [data/README.md](data/README.md) and [docs/experiments/opus100-en-zh-small-run.md](docs/experiments/opus100-en-zh-small-run.md) before interpreting OPUS metrics.

## Testing and Validation

- Data tests cover TSV loading, vocabulary construction, and batch padding.
- Model tests cover forward-pass output shapes for Seq2Seq attention and Transformer models.
- Metric tests cover BLEU/chrF behavior.
- Training smoke test runs one tiny epoch, writes a checkpoint, and writes metrics JSON.
- GitHub Actions installs the package, runs pytest, and executes a one-epoch training smoke test.

## Challenges and Lessons Learned

- Small corpora make tests fast but require clear documentation so results are not overstated.
- Attention and Transformer models need careful tensor-shape checks.
- Keeping BLEU and chrF evaluation local avoids extra dependencies while still providing useful validation signals.
- Larger experiments need data provenance, checksums, seed tracking, and metrics files more than polished README claims.

## Current Scope and Limitations

See [docs/known-limitations.md](docs/known-limitations.md). The checked-in corpus is synthetic; it validates the pipeline, not translation quality. OPUS-100 experiments should be generated locally and recorded with checksums.

## Future Improvements

- Add subword tokenization.
- Track experiments with validation loss and BLEU over epochs.

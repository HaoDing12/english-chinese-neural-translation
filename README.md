# English-Chinese Neural Machine Translation

## Overview

English-Chinese Neural Machine Translation is a compact PyTorch project with a complete neural translation workflow: parallel-corpus loading, tokenization, vocabulary building, Seq2Seq attention, Transformer baseline, training, inference, and BLEU-style evaluation.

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
- Inference CLI for translating an English sentence.
- BLEU-style corpus evaluation.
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
python -m nmt.evaluate --data data/toy_parallel.tsv --checkpoint checkpoints/seq2seq.pt
```

Train the Transformer baseline:

```bash
python -m nmt.train --data data/toy_parallel.tsv --model transformer --epochs 5 --output checkpoints/transformer.pt
```

## Testing and Validation

- Data tests cover TSV loading, vocabulary construction, and batch padding.
- Model tests cover forward-pass output shapes for Seq2Seq attention and Transformer models.
- Training smoke test runs one tiny epoch and writes a checkpoint.
- GitHub Actions installs the package, runs pytest, and executes a one-epoch training smoke test.

## Challenges and Lessons Learned

- Small corpora make tests fast but require clear documentation so results are not overstated.
- Attention and Transformer models need careful tensor-shape checks.
- Keeping BLEU evaluation local avoids an extra dependency while still providing a useful validation signal.

## Future Improvements

- Add a larger open-license dataset download script.
- Add subword tokenization.
- Add beam search decoding.
- Track experiments with validation loss and BLEU over epochs.

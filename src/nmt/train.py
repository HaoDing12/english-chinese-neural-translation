from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from nmt.data import ParallelDataset, build_vocabs, collate_batch, load_parallel_tsv, split_examples
from nmt.models import Seq2SeqAttention, TransformerTranslator


def build_model(model_name: str, source_vocab_size: int, target_vocab_size: int) -> nn.Module:
    if model_name == "seq2seq":
        return Seq2SeqAttention(source_vocab_size, target_vocab_size)
    if model_name == "transformer":
        return TransformerTranslator(source_vocab_size, target_vocab_size)
    raise ValueError(f"unknown model: {model_name}")


def make_loader(dataset: ParallelDataset, pad_id: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=4,
        shuffle=shuffle,
        collate_fn=lambda batch: collate_batch(batch, pad_id),
    )


def average_loss(model: nn.Module, loader: DataLoader, loss_fn: nn.Module) -> float:
    losses: list[float] = []
    model.eval()
    with torch.no_grad():
        for source, target in loader:
            target_input = target[:, :-1]
            target_output = target[:, 1:]
            logits = model(source, target_input)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), target_output.reshape(-1))
            losses.append(float(loss.detach()))
    model.train()
    return sum(losses) / max(len(losses), 1)


def train(
    data_path: str,
    model_name: str,
    epochs: int,
    output_path: str,
    metrics_path: str | None = None,
    seed: int = 7,
) -> float:
    torch.manual_seed(seed)
    examples = load_parallel_tsv(data_path)
    split = split_examples(examples, seed=seed) if len(examples) >= 5 else None
    train_examples = split.train if split else examples
    valid_examples = split.valid if split else examples

    source_vocab, target_vocab = build_vocabs(train_examples)
    train_dataset = ParallelDataset(train_examples, source_vocab, target_vocab)
    valid_dataset = ParallelDataset(valid_examples, source_vocab, target_vocab)
    train_loader = make_loader(train_dataset, source_vocab.pad_id, shuffle=True)
    valid_loader = make_loader(valid_dataset, source_vocab.pad_id, shuffle=False)

    model = build_model(model_name, len(source_vocab), len(target_vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss(ignore_index=target_vocab.pad_id)
    last_loss = 0.0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        for source, target in train_loader:
            target_input = target[:, :-1]
            target_output = target[:, 1:]
            logits = model(source, target_input)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), target_output.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            last_loss = float(loss.detach())
        history.append({
            "epoch": epoch,
            "train_loss": last_loss,
            "valid_loss": average_loss(model, valid_loader, loss_fn),
        })

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "model_state": model.state_dict(),
            "source_vocab": source_vocab.token_to_id,
            "target_vocab": target_vocab.token_to_id,
        },
        output_path,
    )
    if metrics_path:
        Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
        Path(metrics_path).write_text(
            json.dumps(
                {
                    "data_path": data_path,
                    "model_name": model_name,
                    "seed": seed,
                    "train_examples": len(train_examples),
                    "valid_examples": len(valid_examples),
                    "test_examples": len(split.test) if split else 0,
                    "epochs": epochs,
                    "history": history,
                    "final_train_loss": last_loss,
                    "final_valid_loss": history[-1]["valid_loss"] if history else None,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return last_loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/toy_parallel.tsv")
    parser.add_argument("--model", choices=["seq2seq", "transformer"], default="seq2seq")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--output", default="checkpoints/model.pt")
    parser.add_argument("--metrics", default=None)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    loss = train(args.data, args.model, args.epochs, args.output, metrics_path=args.metrics, seed=args.seed)
    print(f"final_loss={loss:.4f}")


if __name__ == "__main__":
    main()

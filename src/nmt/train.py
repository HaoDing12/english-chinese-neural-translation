from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from nmt.data import ParallelDataset, build_vocabs, collate_batch, load_parallel_tsv
from nmt.models import Seq2SeqAttention, TransformerTranslator


def build_model(model_name: str, source_vocab_size: int, target_vocab_size: int) -> nn.Module:
    if model_name == "seq2seq":
        return Seq2SeqAttention(source_vocab_size, target_vocab_size)
    if model_name == "transformer":
        return TransformerTranslator(source_vocab_size, target_vocab_size)
    raise ValueError(f"unknown model: {model_name}")


def train(data_path: str, model_name: str, epochs: int, output_path: str) -> float:
    examples = load_parallel_tsv(data_path)
    source_vocab, target_vocab = build_vocabs(examples)
    dataset = ParallelDataset(examples, source_vocab, target_vocab)
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=lambda batch: collate_batch(batch, source_vocab.pad_id),
    )

    model = build_model(model_name, len(source_vocab), len(target_vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss(ignore_index=target_vocab.pad_id)
    last_loss = 0.0

    for _ in range(epochs):
        for source, target in loader:
            target_input = target[:, :-1]
            target_output = target[:, 1:]
            logits = model(source, target_input)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), target_output.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            last_loss = float(loss.detach())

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
    return last_loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/toy_parallel.tsv")
    parser.add_argument("--model", choices=["seq2seq", "transformer"], default="seq2seq")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--output", default="checkpoints/model.pt")
    args = parser.parse_args()
    loss = train(args.data, args.model, args.epochs, args.output)
    print(f"final_loss={loss:.4f}")


if __name__ == "__main__":
    main()

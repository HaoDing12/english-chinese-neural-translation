from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from nmt.vocab import Vocab


def tokenize_en(text: str) -> list[str]:
    return text.lower().strip().split()


def tokenize_zh(text: str) -> list[str]:
    text = text.strip()
    return text.split() if " " in text else list(text)


@dataclass
class ParallelExample:
    source: list[str]
    target: list[str]


def load_parallel_tsv(path: str | Path) -> list[ParallelExample]:
    examples: list[ParallelExample] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            source, target = line.rstrip("\n").split("\t")
            examples.append(ParallelExample(tokenize_en(source), tokenize_zh(target)))
    return examples


class ParallelDataset(Dataset):
    def __init__(self, examples: list[ParallelExample], source_vocab: Vocab, target_vocab: Vocab):
        self.examples = examples
        self.source_vocab = source_vocab
        self.target_vocab = target_vocab

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        example = self.examples[index]
        source = torch.tensor(self.source_vocab.encode(example.source), dtype=torch.long)
        target = torch.tensor(self.target_vocab.encode(example.target, add_bos=True), dtype=torch.long)
        return source, target


def collate_batch(batch: list[tuple[torch.Tensor, torch.Tensor]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    sources, targets = zip(*batch)
    return (
        pad_sequence(sources, batch_first=True, padding_value=pad_id),
        pad_sequence(targets, batch_first=True, padding_value=pad_id),
    )


def build_vocabs(examples: list[ParallelExample]) -> tuple[Vocab, Vocab]:
    return (
        Vocab.build([example.source for example in examples]),
        Vocab.build([example.target for example in examples]),
    )

from __future__ import annotations

import argparse

from nmt.data import load_parallel_tsv
from nmt.infer import translate
from nmt.metrics import corpus_bleu


def evaluate(data_path: str, checkpoint: str) -> float:
    examples = load_parallel_tsv(data_path)
    references = [example.target for example in examples]
    hypotheses = [translate(" ".join(example.source), checkpoint) for example in examples]
    return corpus_bleu(references, hypotheses)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/toy_parallel.tsv")
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    args = parser.parse_args()
    print(f"bleu={evaluate(args.data, args.checkpoint):.2f}")


if __name__ == "__main__":
    main()

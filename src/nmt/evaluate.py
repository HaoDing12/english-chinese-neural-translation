from __future__ import annotations

import argparse

from nmt.data import load_parallel_tsv
from nmt.infer import translate
from nmt.metrics import chrf_score, corpus_bleu


def evaluate(data_path: str, checkpoint: str, beam_size: int = 1) -> dict[str, float]:
    examples = load_parallel_tsv(data_path)
    references = [example.target for example in examples]
    hypotheses = [translate(" ".join(example.source), checkpoint, beam_size=beam_size) for example in examples]
    return {
        "bleu": corpus_bleu(references, hypotheses),
        "chrf": chrf_score(references, hypotheses),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/toy_parallel.tsv")
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    parser.add_argument("--beam-size", type=int, default=1)
    args = parser.parse_args()
    scores = evaluate(args.data, args.checkpoint, beam_size=args.beam_size)
    print(f"bleu={scores['bleu']:.2f} chrf={scores['chrf']:.2f}")


if __name__ == "__main__":
    main()

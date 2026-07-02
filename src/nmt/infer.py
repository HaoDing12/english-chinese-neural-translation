from __future__ import annotations

import argparse
import math

import torch
import torch.nn.functional as F

from nmt.data import tokenize_en
from nmt.models import Seq2SeqAttention, TransformerTranslator
from nmt.vocab import BOS, EOS, Vocab


def load_checkpoint(path: str):
    checkpoint = torch.load(path, map_location="cpu")
    source_vocab = Vocab(checkpoint["source_vocab"])
    target_vocab = Vocab(checkpoint["target_vocab"])
    model_cls = Seq2SeqAttention if checkpoint["model_name"] == "seq2seq" else TransformerTranslator
    model = model_cls(len(source_vocab), len(target_vocab))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, source_vocab, target_vocab


def translate(text: str, checkpoint_path: str, max_len: int = 20, beam_size: int = 1) -> list[str]:
    model, source_vocab, target_vocab = load_checkpoint(checkpoint_path)
    source = torch.tensor([source_vocab.encode(tokenize_en(text))], dtype=torch.long)
    if beam_size > 1:
        return beam_decode(model, source, target_vocab, max_len=max_len, beam_size=beam_size)
    return greedy_decode(model, source, target_vocab, max_len=max_len)


def greedy_decode(model, source: torch.Tensor, target_vocab: Vocab, max_len: int) -> list[str]:
    generated = [target_vocab.token_to_id[BOS]]
    for _ in range(max_len):
        target = torch.tensor([generated], dtype=torch.long)
        with torch.no_grad():
            logits = model(source, target)
        next_id = int(logits[0, -1].argmax())
        generated.append(next_id)
        if next_id == target_vocab.token_to_id[EOS]:
            break
    return target_vocab.decode(generated)


def beam_decode(model, source: torch.Tensor, target_vocab: Vocab, max_len: int, beam_size: int) -> list[str]:
    eos_id = target_vocab.token_to_id[EOS]
    beams: list[tuple[list[int], float]] = [([target_vocab.token_to_id[BOS]], 0.0)]

    for _ in range(max_len):
        candidates: list[tuple[list[int], float]] = []
        for tokens, score in beams:
            if tokens[-1] == eos_id:
                candidates.append((tokens, score))
                continue
            target = torch.tensor([tokens], dtype=torch.long)
            with torch.no_grad():
                logits = model(source, target)
            log_probs = F.log_softmax(logits[0, -1], dim=-1)
            values, indices = torch.topk(log_probs, beam_size)
            for value, index in zip(values.tolist(), indices.tolist()):
                candidates.append((tokens + [int(index)], score + float(value)))
        beams = sorted(candidates, key=lambda item: normalized_score(item[0], item[1]), reverse=True)[:beam_size]
        if all(tokens[-1] == eos_id for tokens, _ in beams):
            break
    return target_vocab.decode(beams[0][0])


def normalized_score(tokens: list[int], log_prob: float) -> float:
    return log_prob / math.pow(max(len(tokens), 1), 0.7)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    parser.add_argument("--beam-size", type=int, default=1)
    args = parser.parse_args()
    print(" ".join(translate(args.text, args.checkpoint, beam_size=args.beam_size)))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse

import torch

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


def translate(text: str, checkpoint_path: str, max_len: int = 20) -> list[str]:
    model, source_vocab, target_vocab = load_checkpoint(checkpoint_path)
    source = torch.tensor([source_vocab.encode(tokenize_en(text))], dtype=torch.long)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    args = parser.parse_args()
    print(" ".join(translate(args.text, args.checkpoint)))


if __name__ == "__main__":
    main()

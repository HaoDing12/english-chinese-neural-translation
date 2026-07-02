from __future__ import annotations

from dataclasses import dataclass

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"


@dataclass
class Vocab:
    token_to_id: dict[str, int]

    @classmethod
    def build(cls, sentences: list[list[str]], min_freq: int = 1) -> "Vocab":
        counts: dict[str, int] = {}
        for sentence in sentences:
            for token in sentence:
                counts[token] = counts.get(token, 0) + 1

        tokens = [PAD, BOS, EOS, UNK]
        tokens.extend(sorted(token for token, count in counts.items() if count >= min_freq))
        return cls({token: idx for idx, token in enumerate(tokens)})

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[BOS]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[EOS]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK]

    def __len__(self) -> int:
        return len(self.token_to_id)

    def encode(self, tokens: list[str], add_bos: bool = False, add_eos: bool = True) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(self.token_to_id.get(token, self.unk_id) for token in tokens)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int]) -> list[str]:
        id_to_token = {idx: token for token, idx in self.token_to_id.items()}
        result: list[str] = []
        for idx in ids:
            token = id_to_token.get(idx, UNK)
            if token in {PAD, BOS}:
                continue
            if token == EOS:
                break
            result.append(token)
        return result

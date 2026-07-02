from __future__ import annotations

import math
from collections import Counter


def corpus_bleu(references: list[list[str]], hypotheses: list[list[str]], max_n: int = 4) -> float:
    """Small BLEU implementation for deterministic local evaluation."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same length")

    precisions: list[float] = []
    for n in range(1, max_n + 1):
        clipped = 0
        total = 0
        for ref, hyp in zip(references, hypotheses):
            ref_counts = Counter(tuple(ref[i : i + n]) for i in range(max(len(ref) - n + 1, 0)))
            hyp_counts = Counter(tuple(hyp[i : i + n]) for i in range(max(len(hyp) - n + 1, 0)))
            total += sum(hyp_counts.values())
            clipped += sum(min(count, ref_counts[gram]) for gram, count in hyp_counts.items())
        precisions.append((clipped + 1) / (total + 1))

    ref_len = sum(len(ref) for ref in references)
    hyp_len = sum(len(hyp) for hyp in hypotheses)
    brevity = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    return 100.0 * brevity * math.exp(sum(math.log(p) for p in precisions) / max_n)


def chrf_score(references: list[list[str]], hypotheses: list[list[str]], max_n: int = 6, beta: float = 2.0) -> float:
    """Character F-score used as a lightweight second MT quality signal."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same length")

    total_score = 0.0
    for reference, hypothesis in zip(references, hypotheses):
        ref_text = "".join(reference)
        hyp_text = "".join(hypothesis)
        n_scores: list[float] = []
        for n in range(1, max_n + 1):
            ref_counts = Counter(ref_text[i : i + n] for i in range(max(len(ref_text) - n + 1, 0)))
            hyp_counts = Counter(hyp_text[i : i + n] for i in range(max(len(hyp_text) - n + 1, 0)))
            overlap = sum(min(count, ref_counts[gram]) for gram, count in hyp_counts.items())
            precision = overlap / max(sum(hyp_counts.values()), 1)
            recall = overlap / max(sum(ref_counts.values()), 1)
            denom = beta * beta * precision + recall
            n_scores.append(0.0 if denom == 0 else (1 + beta * beta) * precision * recall / denom)
        total_score += sum(n_scores) / max_n
    return 100.0 * total_score / len(references)

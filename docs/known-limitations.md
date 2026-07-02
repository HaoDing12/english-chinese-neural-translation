# Known Limitations

- The checked-in corpus is synthetic and intentionally tiny, so CI results only prove that the pipeline runs.
- The default Chinese tokenizer splits characters when no spaces are present. This is useful for a small baseline but weaker than subword tokenization.
- BLEU and chrF are local, dependency-light implementations intended for reproducible comparison inside this repo, not for leaderboard reporting.
- Beam search improves decoding coverage but does not compensate for tiny training data.
- OPUS-100 experiments should record the sample size, seed, archive checksum, and generated sample checksum before comparing runs.

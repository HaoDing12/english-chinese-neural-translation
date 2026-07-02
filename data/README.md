# Data Notes

`toy_parallel.tsv` is a tiny synthetic corpus for tests and CI smoke runs. It is not a translation benchmark and should not be used to claim model quality.

For a bounded English-Chinese experiment, use:

```bash
python scripts/prepare_opus100_en_zh.py --sample-size 2000 --output data/opus100_en_zh_sample.tsv
```

The script downloads OPUS-100 en-zh locally, reservoir-samples sentence pairs, and writes a checksum beside the sample. Generated OPUS data is intentionally ignored by Git because the full corpus is large and downstream users should fetch it from the original source.

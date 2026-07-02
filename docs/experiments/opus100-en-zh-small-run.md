# OPUS-100 en-zh Small-Run Plan

This is the intended reproducible experiment path for a local machine or a scheduled CI job, not the default pull-request workflow.

```bash
python scripts/prepare_opus100_en_zh.py --sample-size 2000 --seed 7 --output data/opus100_en_zh_sample.tsv
python -m nmt.train \
  --data data/opus100_en_zh_sample.tsv \
  --model transformer \
  --epochs 3 \
  --output checkpoints/opus100-transformer.pt \
  --metrics runs/opus100-small-transformer/metrics.json
python -m nmt.evaluate \
  --data data/opus100_en_zh_sample.tsv \
  --checkpoint checkpoints/opus100-transformer.pt \
  --beam-size 4
```

Record the archive checksum printed by the sampling script, the generated sample checksum, the final train/validation loss, BLEU, chrF, hardware, and approximate runtime. Do not compare runs unless sample size, seed, tokenizer, and model type match.

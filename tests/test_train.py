from pathlib import Path
import json

from nmt.train import train


def test_tiny_training_smoke(tmp_path: Path):
    output = tmp_path / "model.pt"
    metrics = tmp_path / "metrics.json"
    loss = train("data/toy_parallel.tsv", "seq2seq", epochs=1, output_path=str(output), metrics_path=str(metrics))
    assert loss > 0
    assert output.exists()
    written = json.loads(metrics.read_text(encoding="utf-8"))
    assert written["train_examples"] > 0
    assert written["valid_examples"] > 0
    assert written["history"][0]["valid_loss"] > 0

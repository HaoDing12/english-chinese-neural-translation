from pathlib import Path

from nmt.train import train


def test_tiny_training_smoke(tmp_path: Path):
    output = tmp_path / "model.pt"
    loss = train("data/toy_parallel.tsv", "seq2seq", epochs=1, output_path=str(output))
    assert loss > 0
    assert output.exists()

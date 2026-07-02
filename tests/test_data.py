import torch

from nmt.data import ParallelDataset, build_vocabs, collate_batch, load_parallel_tsv


def test_parallel_dataset_and_collate():
    examples = load_parallel_tsv("data/toy_parallel.tsv")
    source_vocab, target_vocab = build_vocabs(examples)
    dataset = ParallelDataset(examples[:2], source_vocab, target_vocab)
    source, target = collate_batch([dataset[0], dataset[1]], source_vocab.pad_id)

    assert source.shape[0] == 2
    assert target.shape[0] == 2
    assert torch.is_tensor(source)
    assert target[0, 0].item() == target_vocab.bos_id

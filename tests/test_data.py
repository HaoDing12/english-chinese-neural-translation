import torch

from nmt.data import ParallelDataset, build_vocabs, collate_batch, load_parallel_tsv, split_examples


def test_parallel_dataset_and_collate():
    examples = load_parallel_tsv("data/toy_parallel.tsv")
    source_vocab, target_vocab = build_vocabs(examples)
    dataset = ParallelDataset(examples[:2], source_vocab, target_vocab)
    source, target = collate_batch([dataset[0], dataset[1]], source_vocab.pad_id)

    assert source.shape[0] == 2
    assert target.shape[0] == 2
    assert torch.is_tensor(source)
    assert target[0, 0].item() == target_vocab.bos_id


def test_split_examples_is_seeded_and_keeps_all_partitions():
    examples = load_parallel_tsv("data/toy_parallel.tsv")
    first = split_examples(examples, seed=11)
    second = split_examples(examples, seed=11)

    assert [example.source for example in first.train] == [example.source for example in second.train]
    assert first.train
    assert first.valid
    assert first.test

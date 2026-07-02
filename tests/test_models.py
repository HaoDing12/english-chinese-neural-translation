import torch

from nmt.models import Seq2SeqAttention, TransformerTranslator


def test_seq2seq_forward_shape():
    model = Seq2SeqAttention(20, 30, embed_dim=16, hidden_dim=24)
    logits = model(torch.randint(0, 20, (2, 5)), torch.randint(0, 30, (2, 4)))
    assert logits.shape == (2, 4, 30)


def test_transformer_forward_shape():
    model = TransformerTranslator(20, 30, embed_dim=16, heads=4, layers=1)
    logits = model(torch.randint(0, 20, (2, 5)), torch.randint(0, 30, (2, 4)))
    assert logits.shape == (2, 4, 30)

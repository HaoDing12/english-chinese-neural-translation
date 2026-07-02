from __future__ import annotations

import math

import torch
from torch import nn


class Seq2SeqAttention(nn.Module):
    def __init__(self, source_vocab_size: int, target_vocab_size: int, embed_dim: int = 64, hidden_dim: int = 96):
        super().__init__()
        self.encoder_embed = nn.Embedding(source_vocab_size, embed_dim, padding_idx=0)
        self.decoder_embed = nn.Embedding(target_vocab_size, embed_dim, padding_idx=0)
        self.encoder = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(hidden_dim * 2, hidden_dim)
        self.attn_projection = nn.Linear(hidden_dim * 2, hidden_dim)
        self.decoder = nn.GRU(embed_dim + hidden_dim * 2, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim + hidden_dim * 2, target_vocab_size)

    def forward(self, source: torch.Tensor, target_input: torch.Tensor) -> torch.Tensor:
        encoder_output, hidden = self.encoder(self.encoder_embed(source))
        hidden = torch.tanh(self.bridge(torch.cat([hidden[-2], hidden[-1]], dim=-1))).unsqueeze(0)

        logits = []
        projected_encoder = self.attn_projection(encoder_output)
        for step in range(target_input.size(1)):
            embedded = self.decoder_embed(target_input[:, step : step + 1])
            scores = torch.bmm(projected_encoder, hidden[-1].unsqueeze(2)).squeeze(2)
            attention = torch.softmax(scores, dim=1)
            context = torch.bmm(attention.unsqueeze(1), encoder_output)
            decoder_input = torch.cat([embedded, context], dim=-1)
            decoder_output, hidden = self.decoder(decoder_input, hidden)
            logits.append(self.output(torch.cat([decoder_output, context], dim=-1)))
        return torch.cat(logits, dim=1)


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 256):
        super().__init__()
        positions = torch.arange(max_len).unsqueeze(1)
        div_terms = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        encoding = torch.zeros(max_len, dim)
        encoding[:, 0::2] = torch.sin(positions * div_terms)
        encoding[:, 1::2] = torch.cos(positions * div_terms)
        self.register_buffer("encoding", encoding.unsqueeze(0))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.encoding[:, : tokens.size(1)]


class TransformerTranslator(nn.Module):
    def __init__(
        self,
        source_vocab_size: int,
        target_vocab_size: int,
        embed_dim: int = 64,
        heads: int = 4,
        layers: int = 2,
    ):
        super().__init__()
        self.source_embed = nn.Embedding(source_vocab_size, embed_dim, padding_idx=0)
        self.target_embed = nn.Embedding(target_vocab_size, embed_dim, padding_idx=0)
        self.position = PositionalEncoding(embed_dim)
        self.transformer = nn.Transformer(
            d_model=embed_dim,
            nhead=heads,
            num_encoder_layers=layers,
            num_decoder_layers=layers,
            dim_feedforward=embed_dim * 4,
            batch_first=True,
        )
        self.output = nn.Linear(embed_dim, target_vocab_size)

    def forward(self, source: torch.Tensor, target_input: torch.Tensor) -> torch.Tensor:
        target_len = target_input.size(1)
        causal_mask = torch.triu(torch.ones(target_len, target_len, device=target_input.device), diagonal=1).bool()
        source_padding = source.eq(0)
        target_padding = target_input.eq(0)
        source_emb = self.source_embed(source) + self.position(source)
        target_emb = self.target_embed(target_input) + self.position(target_input)
        output = self.transformer(
            source_emb,
            target_emb,
            tgt_mask=causal_mask,
            src_key_padding_mask=source_padding,
            tgt_key_padding_mask=target_padding,
            memory_key_padding_mask=source_padding,
        )
        return self.output(output)

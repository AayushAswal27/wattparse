"""LSTM state model: noisy seq2point power -> clean ON/OFF states.

Replaces the threshold in metrics.to_states. A threshold decides each
timestep in isolation - the same weakness that makes CO fire on 20-minute
plateaus. An LSTM carries state, so it can learn that a dishwasher stays on
for an hour once started and that a 30-second spike after silence is noise.

Bidirectional because this is offline analysis: seeing what happens after a
rise helps decide whether the rise was a real start
"""

from __future__ import annotations

import torch
import torch.nn as nn


class StateLSTM(nn.Module):
    def __init__(self, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1, hidden_size=hidden, num_layers=layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden * 2, 1)   # *2 for bidirectional

    def forward(self, x):
        # x: (batch, seq_len) or (batch, seq_len, 1) -> logits (batch, seq_len)
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        out, _ = self.lstm(x)
        return self.head(out).squeeze(-1)

    def describe(self):
        n = sum(p.numel() for p in self.parameters())
        return "StateLSTM hidden=%d layers=%d params=%s" % (
            self.lstm.hidden_size, self.lstm.num_layers, f"{n:,}")
from __future__ import annotations

import torch
import torch.nn as nn


class SimplePPGAccMLP(nn.Module):
    def __init__(self, seq_len: int = 512, in_channels: int = 4):
        super().__init__()

        input_dim = seq_len * in_channels

        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 1),
        )

    def forward(self, ppg: torch.Tensor, acc: torch.Tensor) -> torch.Tensor:
        """
        ppg: [B, L, 1]
        acc: [B, L, 3]
        """
        x = torch.cat([ppg, acc], dim=-1)   # [B, L, 4]
        x = x.reshape(x.size(0), -1)        # [B, L*4]
        out = self.net(x)                   # [B, 1]
        return out.squeeze(-1)              # [B]
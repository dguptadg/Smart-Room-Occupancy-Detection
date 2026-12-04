"""SENSENet architecture from the Project Silf research source."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------- groups
# Sensor groups for regime dropout, defined over BOTH streams. Mixed
# cross-sensor features (ratios, logic flags, gas_index) belong to GAS: they
# are meaningless when the gas channels are gone.
GROUPS_SEQ = {
    "gas": ["co2", "tvoc", "eco2", "co2_rate", "tvoc_rate", "eco2_co2_div",
            "co2_dev"],
    "motion": ["motion_frac", "time_since_motion_s"],
    "temp": ["temp"],
}
GROUPS_FEAT = {
    "gas": ["co2", "tvoc", "eco2", "co2_rate", "co2_rate_1m", "co2_rate_10m",
            "tvoc_rate", "co2_roll_mean", "co2_roll_std", "tvoc_roll_mean",
            "tvoc_roll_std", "tvoc_co2_ratio", "eco2_co2_div", "co2_dev",
            "tvoc_dev", "gas_up_no_motion", "motion_no_gas", "gas_index",
            "co2_persist_min", "tvoc_persist_min", "co2_fall_persist_min"],
    "motion": ["motion_frac", "motion_count_60s", "time_since_motion_s",
               "motion_density_10m", "motion_hold_1m", "motion_hold_3m",
               "motion_hold_5m", "motion_hold_10m", "motion_count_5m",
               "motion_count_15m"],
    "temp": ["temp", "temp_rate", "temp_dev"],
}


def group_indices(names: list[str], groups: dict) -> dict[str, list[int]]:
    idx = {}
    for g, cols in groups.items():
        idx[g] = [i for i, n in enumerate(names) if n in cols]
    return idx


# ---------------------------------------------------------------- blocks
class CausalConv(nn.Module):
    """Left-padded Conv1d: output at t sees only <= t."""

    def __init__(self, cin, cout, k, dilation):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, k, dilation=dilation)

    def forward(self, x):                     # x: [B, C, T]
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, ch, k, dilation, dropout):
        super().__init__()
        self.c1 = CausalConv(ch, ch, k, dilation)
        self.c2 = CausalConv(ch, ch, k, dilation)
        self.n1 = nn.GroupNorm(1, ch)         # LayerNorm over channels
        self.n2 = nn.GroupNorm(1, ch)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.drop(self.act(self.n1(self.c1(x))))
        h = self.drop(self.act(self.n2(self.c2(h))))
        return x + h


class SENSENet(nn.Module):
    """Dual-stream causal TCN with regime dropout.

    forward(xa, xb) with xa [B, T, Ca] z-scored sequence channels and
    xb [B, Cb] z-scored engineered features of the last frame.
    """

    def __init__(self, seq_channels: list[str], feat_names: list[str],
                 hidden: int = 64, blocks: int = 4, k: int = 3,
                 dropout: float = 0.1, p_regime: float = 0.3,
                 backbone: str = "tcn"):
        super().__init__()
        self.gi_seq = group_indices(seq_channels, GROUPS_SEQ)
        self.gi_feat = group_indices(feat_names, GROUPS_FEAT)
        self.group_names = list(GROUPS_SEQ)
        self.p_regime = p_regime
        self.backbone = backbone

        ca, cb = len(seq_channels), len(feat_names)
        self.inproj = nn.Conv1d(ca, hidden, 1)
        if backbone == "tcn":
            self.tcn = nn.Sequential(*[TCNBlock(hidden, k, 2 ** i, dropout)
                                       for i in range(blocks)])
        else:                                  # gru backbone for ablation
            self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(cb, hidden), nn.GELU(),
                                 nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(dropout),
                                  nn.Linear(2 * hidden, hidden // 2),
                                  nn.GELU(), nn.Linear(hidden // 2, 1))

    def _regime_dropout(self, xa, xb):
        """Per-sample: with prob p_regime, zero ONE sensor group in both
        streams (mutually exclusive; groups equally likely)."""
        u = torch.rand(xa.shape[0], device=xa.device)
        n = len(self.group_names)
        drop = u < self.p_regime                       # which samples drop
        which = (u * n / self.p_regime).long().clamp(max=n - 1)
        xa, xb = xa.clone(), xb.clone()
        for gi, g in enumerate(self.group_names):
            idx = torch.nonzero(drop & (which == gi), as_tuple=True)[0]
            if len(idx):
                for j in self.gi_seq[g]:
                    xa[idx, :, j] = 0.0
                for j in self.gi_feat[g]:
                    xb[idx, j] = 0.0
        return xa, xb

    def forward(self, xa, xb):
        if self.training and self.p_regime > 0:
            xa, xb = self._regime_dropout(xa, xb)
        h = self.inproj(xa.transpose(1, 2))                # [B, H, T]
        if self.backbone == "tcn":
            h = self.tcn(h)[:, :, -1]                      # causal last step
        else:
            h, _ = self.gru(h.transpose(1, 2))
            h = h[:, -1]
        z = torch.cat([h, self.mlp(xb)], dim=1)
        return self.head(z).squeeze(-1)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)



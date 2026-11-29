from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class HourlyGRUOutput:
    """Outputs for the hourly time-series GRU baseline.

    z_patient: [B, D]
    mortality_logit: [B]
    """

    z_patient: torch.Tensor
    mortality_logit: torch.Tensor


class HourlyGRUNoDeltaMortalityBaseline(nn.Module):
    """Read hourly ICU values and masks with a single GRU, excluding delta features."""

    def __init__(self, n_features: int, d_model: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.input_mlp = nn.Sequential(
            nn.Linear(n_features * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=1,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, value: torch.Tensor, mask: torch.Tensor, delta: torch.Tensor) -> HourlyGRUOutput:
        x = torch.cat([value.float(), mask.float()], dim=-1)
        token = self.input_mlp(x)
        _, hidden = self.gru(token)
        z_patient = self.norm(hidden[-1])
        mortality_logit = self.head(z_patient).squeeze(-1)
        return HourlyGRUOutput(z_patient=z_patient, mortality_logit=mortality_logit)

    def forward_causal_sequence(
        self,
        value: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
    ) -> HourlyGRUOutput:
        x = torch.cat([value.float(), mask.float()], dim=-1)
        token = self.input_mlp(x)
        hidden, _ = self.gru(token)
        z_patient = self.norm(hidden)
        mortality_logit = self.head(z_patient).squeeze(-1)
        return HourlyGRUOutput(z_patient=z_patient, mortality_logit=mortality_logit)


class ConCareTemporalAttention(nn.Module):
    """ConCare temporal attention over one feature trajectory.

    This is the "new" attention type used by the released ConCare notebook,
    extended from a last-step readout to all causal query hours.
    """

    def __init__(self, d_model: int, attention_hidden_dim: int = 8) -> None:
        super().__init__()
        self.w_t = nn.Parameter(torch.empty(d_model, attention_hidden_dim))
        self.w_x = nn.Parameter(torch.empty(d_model, attention_hidden_dim))
        self.rate = nn.Parameter(torch.zeros(1) + 0.8)
        nn.init.kaiming_uniform_(self.w_t, a=5**0.5)
        nn.init.kaiming_uniform_(self.w_x, a=5**0.5)
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch_size, n_time, _ = hidden.shape
        query = torch.matmul(hidden, self.w_t)
        key = torch.matmul(hidden, self.w_x)
        dot_product = torch.bmm(query, key.transpose(1, 2))

        time_ids = torch.arange(n_time, device=hidden.device)
        decays = (time_ids[:, None] - time_ids[None, :] + 1).clamp_min(1).float()
        decays = decays.unsqueeze(0)
        denom = self.sigmoid(self.rate) * torch.log(2.72 + (1 - self.sigmoid(dot_product))) * decays
        scores = self.relu(self.sigmoid(dot_product) / denom.clamp_min(1e-6))

        future_mask = time_ids[None, :] > time_ids[:, None]
        scores = scores.masked_fill(future_mask.unsqueeze(0), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        return torch.bmm(weights, hidden)


class ConCareFinalAttention(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        query = self.w_q(tokens[:, -1, :]).unsqueeze(-1)
        key = self.w_k(tokens)
        value = self.w_v(tokens)
        scores = torch.bmm(key, query).squeeze(-1)
        weights = self.dropout(torch.softmax(scores, dim=-1))
        return torch.bmm(weights.unsqueeze(1), value).squeeze(1)


class HourlyConCareBaseline(nn.Module):
    """ConCare-style feature-context baseline for hourly ICU series.

    This adaptation keeps the shared input protocol used by other neural
    baselines: dynamic values and observation masks only unless use_delta=True.
    It follows the released ConCare logic: per-feature GRU, temporal attention
    within each feature, feature-level self-attention, and final QKV attention.
    """

    def __init__(
        self,
        n_features: int,
        n_time_steps: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        use_delta: bool = False,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.n_time_steps = n_time_steps
        self.use_delta = use_delta
        input_dim = 3 if use_delta else 2
        self.feature_grus = nn.ModuleList(
            [
                nn.GRU(
                    input_size=input_dim,
                    hidden_size=d_model,
                    num_layers=1,
                    batch_first=True,
                )
                for _ in range(n_features)
            ]
        )
        self.temporal_attentions = nn.ModuleList(
            [ConCareTemporalAttention(d_model) for _ in range(n_features)]
        )
        self.summary_token = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.feature_context = nn.TransformerEncoder(layer, num_layers=max(1, n_layers))
        self.final_attention = ConCareFinalAttention(d_model, dropout)
        self.output_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def _feature_input(self, value: torch.Tensor, mask: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        if self.use_delta:
            return torch.stack(
                [value.float(), mask.float(), torch.log1p(delta.float())],
                dim=-1,
            )
        return torch.stack([value.float(), mask.float()], dim=-1)

    def _encode_sequence(self, value: torch.Tensor, mask: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        batch_size, n_time, n_features = value.shape
        measurement = self._feature_input(value, mask, delta)
        feature_contexts = []
        for feature_idx in range(n_features):
            hidden, _ = self.feature_grus[feature_idx](measurement[:, :, feature_idx, :])
            feature_contexts.append(self.temporal_attentions[feature_idx](hidden))
        feature_tokens = torch.stack(feature_contexts, dim=2)
        summary = self.summary_token.expand(batch_size, n_time, 1, -1)
        feature_tokens = torch.cat([feature_tokens, summary], dim=2)
        contextual = self.feature_context(feature_tokens.reshape(batch_size * n_time, n_features + 1, -1))
        pooled = self.final_attention(contextual).reshape(batch_size, n_time, -1)
        return self.output_norm(pooled)

    def forward(self, value: torch.Tensor, mask: torch.Tensor, delta: torch.Tensor) -> HourlyGRUOutput:
        sequence = self._encode_sequence(value, mask, delta)
        z_patient = sequence[:, -1]
        mortality_logit = self.head(z_patient).squeeze(-1)
        return HourlyGRUOutput(z_patient=z_patient, mortality_logit=mortality_logit)

    def forward_causal_sequence(
        self,
        value: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
    ) -> HourlyGRUOutput:
        z_patient = self._encode_sequence(value, mask, delta)
        mortality_logit = self.head(z_patient).squeeze(-1)
        return HourlyGRUOutput(z_patient=z_patient, mortality_logit=mortality_logit)

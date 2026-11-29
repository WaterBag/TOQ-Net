from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn




@dataclass
class DualAxisOutput:
    z_patient: torch.Tensor
    z_time: torch.Tensor
    z_feature: torch.Tensor
    mortality_logit: torch.Tensor
    feature_tokens: torch.Tensor | None = None
    reconstruction_value: torch.Tensor | None = None
    time_mortality_logit: torch.Tensor | None = None
    feature_mortality_logit: torch.Tensor | None = None


class TokenAttentionPool(nn.Module):
    """Attention pooling over a token axis."""

    def __init__(self, d_model: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d_model, d_model), nn.Tanh(), nn.Linear(d_model, 1))

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.score(tokens).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), -1e9)
        weights = torch.softmax(scores, dim=-1)
        if mask is not None:
            weights = weights * mask.float()
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pooled = torch.sum(weights.unsqueeze(-1) * tokens, dim=-2)
        return pooled, weights


class DenseDualAxisICUEncoder(nn.Module):
    """Dense feature-trajectory ICU encoder.

    Inputs:
        value: [B, T, F]
        mask: [B, T, F]
        delta: [B, T, F]
    Outputs:
        z_patient, z_time, z_feature, mortality_logit
    """

    def __init__(
        self,
        n_features: int,
        n_time_steps: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        use_delta: bool = True,
        disable_temporal_transformer: bool = False,
        disable_feature_transformer: bool = False,
        use_pattern_embedding: bool = False,
        use_latest_shortcut: bool = False,
    ):
        super().__init__()
        self.n_features = n_features
        self.n_time_steps = n_time_steps
        self.use_delta = use_delta
        self.disable_temporal_transformer = disable_temporal_transformer
        self.disable_feature_transformer = disable_feature_transformer
        self.use_pattern_embedding = use_pattern_embedding
        self.use_latest_shortcut = use_latest_shortcut
        measurement_dim = 3 if use_delta else 2
        self.measurement_mlp = nn.Sequential(
            nn.Linear(measurement_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.feature_emb = nn.Embedding(n_features, d_model)
        self.time_emb = nn.Embedding(n_time_steps, d_model)
        self.measurement_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        if use_pattern_embedding:
            self.pattern_proj = nn.Sequential(
                nn.Linear(2, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
        if use_latest_shortcut:
            self.latest_proj = nn.Sequential(
                nn.Linear(2, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.latest_shortcut_norm = nn.LayerNorm(d_model)

        self.feature_pool_per_time = TokenAttentionPool(d_model)
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(temporal_layer, num_layers=n_layers)
        self.time_pool = TokenAttentionPool(d_model)

        self.trajectory_gru = nn.GRU(d_model, d_model, batch_first=True)
        if disable_feature_transformer:
            self.feature_transformer = nn.Identity()
        else:
            feature_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.feature_transformer = nn.TransformerEncoder(feature_layer, num_layers=n_layers)
        self.feature_pool = TokenAttentionPool(d_model)

        self.fusion = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.mortality_head = nn.Linear(d_model, 1)

    def forward(self, value: torch.Tensor, mask: torch.Tensor, delta: torch.Tensor) -> DualAxisOutput:
        pattern = latest_input = None
        if self.use_pattern_embedding or self.use_latest_shortcut:
            pattern, latest_input = self._causal_measurement_context(value, mask)
        token = self._measurement_token(value, mask, delta, pattern)
        z_patient, z_time, z_feature, feature_tokens = self._encode_patient(token, latest_input)
        mortality_logit = self.mortality_head(z_patient).squeeze(-1)
        return DualAxisOutput(
            z_patient=z_patient,
            z_time=z_time,
            z_feature=z_feature,
            mortality_logit=mortality_logit,
            feature_tokens=feature_tokens,
        )

    @staticmethod
    def _causal_measurement_context(
        value: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        mask_bool = mask.bool()
        mask_float = mask_bool.float()
        n_time = value.shape[1]

        cumulative_count = mask_float.cumsum(dim=1)
        count24 = cumulative_count.clone()
        if n_time > 24:
            count24[:, 24:] = cumulative_count[:, 24:] - cumulative_count[:, :-24]

        recency = torch.empty_like(value, dtype=torch.float32)
        latest = torch.zeros_like(value, dtype=torch.float32)
        has_latest = torch.zeros_like(mask_bool)
        last_observed = torch.full(
            (value.shape[0], value.shape[2]),
            -1,
            dtype=torch.long,
            device=value.device,
        )
        current_latest = torch.zeros_like(value[:, 0], dtype=torch.float32)
        current_has_latest = torch.zeros_like(mask_bool[:, 0])
        for time_index in range(n_time):
            observed = mask_bool[:, time_index]
            time_value = torch.full_like(last_observed, time_index)
            last_observed = torch.where(observed, time_value, last_observed)
            never_observed = last_observed < 0
            recency[:, time_index] = torch.where(
                never_observed,
                torch.full_like(last_observed, time_index + 1),
                time_value - last_observed,
            ).float()
            current_latest = torch.where(
                observed,
                value[:, time_index].float(),
                current_latest,
            )
            current_has_latest = current_has_latest | observed
            latest[:, time_index] = current_latest
            has_latest[:, time_index] = current_has_latest

        recency_norm = torch.log1p(recency.clamp(max=24.0)) / math.log(25.0)
        count24_norm = torch.log1p(count24.clamp(max=24.0)) / math.log(25.0)
        pattern = torch.stack([recency_norm, count24_norm], dim=-1)
        latest_input = torch.stack([latest, has_latest.float()], dim=-1)
        return pattern, latest_input

    def _measurement_token(
        self,
        value: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        pattern: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, n_time, n_features = value.shape
        if self.use_delta:
            measurement = torch.stack([value.float(), mask.float(), torch.log1p(delta.float())], dim=-1)
        else:
            measurement = torch.stack([value.float(), mask.float()], dim=-1)
        token = self.measurement_mlp(measurement)
        time_ids = torch.arange(n_time, device=value.device)
        feature_ids = torch.arange(n_features, device=value.device)
        token = token + self.time_emb(time_ids)[None, :, None, :] + self.feature_emb(feature_ids)[None, None, :, :]
        if self.use_pattern_embedding:
            if pattern is None:
                raise ValueError("Pattern embedding requires causal measurement context.")
            token = token + self.pattern_proj(pattern)
        return self.dropout(self.measurement_norm(token))

    def _encode_patient(
        self,
        token: torch.Tensor,
        latest_input: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, n_time, n_features, _ = token.shape
        time_tokens, _ = self.feature_pool_per_time(token, mask=None)
        if not self.disable_temporal_transformer:
            time_tokens = self.temporal_transformer(time_tokens)
        z_time, _ = self.time_pool(time_tokens)

        feature_sequences = token.permute(0, 2, 1, 3).contiguous().view(batch_size * n_features, n_time, -1)
        _, hidden = self.trajectory_gru(feature_sequences)
        feature_tokens = hidden[-1].view(batch_size, n_features, -1)
        if self.use_latest_shortcut:
            if latest_input is None:
                raise ValueError("Latest shortcut requires causal measurement context.")
            feature_tokens = self.latest_shortcut_norm(
                feature_tokens + self.latest_proj(latest_input[:, -1])
            )
        if not self.disable_feature_transformer:
            feature_tokens = self.feature_transformer(feature_tokens)
        z_feature, _ = self.feature_pool(feature_tokens)

        z_patient = self.fusion(torch.cat([z_time, z_feature], dim=-1))
        return z_patient, z_time, z_feature, feature_tokens

    def _causal_pool_sequence(self, tokens: torch.Tensor, pool: TokenAttentionPool) -> tuple[torch.Tensor, torch.Tensor]:
        n_time = tokens.shape[1]
        scores = pool.score(tokens).squeeze(-1)
        causal_mask = torch.ones(n_time, n_time, device=tokens.device, dtype=torch.bool).tril()
        prefix_scores = scores[:, None, :].expand(-1, n_time, -1).masked_fill(~causal_mask[None, :, :], -1e9)
        weights = torch.softmax(prefix_scores, dim=-1)
        pooled = torch.bmm(weights, tokens)
        return pooled, weights

    def forward_causal_sequence(self, value: torch.Tensor, mask: torch.Tensor, delta: torch.Tensor) -> DualAxisOutput:
        batch_size, n_time, n_features = value.shape
        pattern = latest_input = None
        if self.use_pattern_embedding or self.use_latest_shortcut:
            pattern, latest_input = self._causal_measurement_context(value, mask)
        token = self._measurement_token(value, mask, delta, pattern)

        time_tokens, _ = self.feature_pool_per_time(token, mask=None)
        if not self.disable_temporal_transformer:
            temporal_mask = torch.ones(n_time, n_time, device=value.device, dtype=torch.bool).triu(1)
            time_tokens = self.temporal_transformer(time_tokens, mask=temporal_mask)
        z_time, _ = self._causal_pool_sequence(time_tokens, self.time_pool)

        feature_sequences = token.permute(0, 2, 1, 3).contiguous().view(batch_size * n_features, n_time, -1)
        feature_steps, _ = self.trajectory_gru(feature_sequences)
        if self.use_latest_shortcut:
            latest_sequences = (
                latest_input.permute(0, 2, 1, 3)
                .contiguous()
                .view(batch_size * n_features, n_time, 2)
            )
            feature_steps = self.latest_shortcut_norm(
                feature_steps + self.latest_proj(latest_sequences)
            )
        feature_tokens = (
            feature_steps.view(batch_size, n_features, n_time, -1)
            .permute(0, 2, 1, 3)
            .contiguous()
            .view(batch_size * n_time, n_features, -1)
        )
        if not self.disable_feature_transformer:
            feature_tokens = self.feature_transformer(feature_tokens)
        z_feature, _ = self.feature_pool(feature_tokens)
        z_feature = z_feature.view(batch_size, n_time, -1)
        feature_tokens = feature_tokens.view(batch_size, n_time, n_features, -1)

        z_patient = self.fusion(torch.cat([z_time, z_feature], dim=-1))
        mortality_logit = self.mortality_head(z_patient).squeeze(-1)
        return DualAxisOutput(
            z_patient=z_patient,
            z_time=z_time,
            z_feature=z_feature,
            mortality_logit=mortality_logit,
            feature_tokens=feature_tokens,
        )

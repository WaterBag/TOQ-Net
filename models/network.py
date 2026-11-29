"""Published six-organ models. Inputs are (batch, 72, 38); outputs are logits."""
import math

import torch
from torch import nn

from .baselines import HourlyConCareBaseline, HourlyGRUNoDeltaMortalityBaseline
from .trajectory import DenseDualAxisICUEncoder

PARAMETERS = {"toq": 262405, "no_feature_transformer": 162437, "no_query": 262218,
              "gru": 34631, "matched_gru": 262181, "iocmt": 67587, "concare": 598189}


class OrganModel(nn.Module):
    def __init__(self, name="toq", horizon=4):
        super().__init__()
        if name not in PARAMETERS or horizon not in (4, 8, 16, 24):
            raise ValueError((name, horizon))
        self.name = name
        self.queries = 72 - horizon
        width = 187 if name == "matched_gru" else 64
        if name == "iocmt":
            self.input_mlp = nn.Sequential(nn.Linear(76, width), nn.GELU(), nn.Dropout(.1),
                                           nn.Linear(width, width))
            self.gru = nn.GRU(width, width, batch_first=True)
            self.organ_proj = nn.Linear(width, 6 * width)
            self.organ_q = nn.Linear(width, width)
            self.organ_k = nn.Linear(width, width)
            self.organ_beta = nn.Sequential(nn.Linear(2 * width, 1), nn.Sigmoid())
            self.organ_head = nn.Linear(width, 1)
            # Registered in the study checkpoint; unused by the FD loss.
            self.mortality_head = nn.Linear(width, 1)
            return
        if name in ("gru", "matched_gru"):
            self.encoder = HourlyGRUNoDeltaMortalityBaseline(38, width)
        elif name == "concare":
            self.encoder = HourlyConCareBaseline(38, 72, width, 4, 1, use_delta=False)
        else:
            self.encoder = DenseDualAxisICUEncoder(38, 72, use_delta=False,
                disable_temporal_transformer=name!="no_query", disable_feature_transformer=name=="no_feature_transformer")
        if name in ("toq", "no_feature_transformer"):
            self.organ_feature_query = nn.Embedding(6, width)
            self.organ_feature_norm = nn.LayerNorm(width)
            self.organ_feature_head = nn.Linear(width, 1)
        else:
            self.fd_head = nn.Linear(width, 6)

    def read_queries(self, tokens):
        weights = (torch.einsum("btfd,od->btof", tokens, self.organ_feature_query.weight)
                   / math.sqrt(tokens.size(-1))).softmax(-1)
        context = torch.einsum("btof,btfd->btod", weights, tokens)
        return self.organ_feature_head(self.organ_feature_norm(context)).squeeze(-1), weights

    def forward(self, value, mask, return_attention=False):
        if self.name == "iocmt":
            state, _ = self.gru(self.input_mlp(torch.cat((value, mask), dim=-1)))
            organ = self.organ_proj(state).reshape(*state.shape[:2], 6, 64)
            scores = self.organ_q(organ) @ self.organ_k(organ).transpose(-1, -2) / 8
            scores = scores.masked_fill(torch.eye(6, device=value.device, dtype=torch.bool), -1e9)
            context = scores.softmax(-1) @ organ
            beta = self.organ_beta(torch.cat((organ, context), dim=-1))
            return self.organ_head((1-beta)*organ + beta*context).squeeze(-1)[:, :self.queries]
        encoded = self.encoder.forward_causal_sequence(value, mask, None)
        if self.name in ("toq", "no_feature_transformer"):
            logits, attention = self.read_queries(encoded.feature_tokens[:, :self.queries])
            return (logits, attention) if return_attention else logits
        state = encoded.z_feature if self.name == "no_query" else encoded.z_patient
        return self.fd_head(state[:, :self.queries])

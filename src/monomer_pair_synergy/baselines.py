"""Fold-local mean and concatenated Deep Sets comparators."""

from collections import defaultdict
from bisect import bisect_right
from statistics import fmean

import torch
from torch import nn

from .dataset import P9


MODELS = ("B0", "B1", "B2", "B3", "B4a", "B4b", "DBAR-Net")
DOSE_BOUNDS_UM = (1.0, 5.0, 20.0)


def _dose_buckets(row):
    return tuple(sorted(bisect_right(DOSE_BOUNDS_UM, member.dose_uM) for member in row.members))


class EndpointMean:
    """Use exact endpoint and both member dose buckets, with exact-endpoint fallback."""

    def __init__(self, rows):
        by_bucket = defaultdict(list)
        by_endpoint = defaultdict(list)
        for row in rows:
            by_bucket[row.endpoint, _dose_buckets(row)].append(row.scale.value)
            by_endpoint[row.endpoint].append(row.scale.value)
        self.by_bucket = {key: fmean(values) for key, values in by_bucket.items()}
        self.by_endpoint = {key: fmean(values) for key, values in by_endpoint.items()}

    def predict(self, row):
        keyed = (row.endpoint, _dose_buckets(row))
        if keyed in self.by_bucket:
            return self.by_bucket[keyed], "exact_endpoint_dose_bucket"
        if row.endpoint in self.by_endpoint:
            return self.by_endpoint[row.endpoint], "exact_endpoint_fallback"
        return None, "no_training_observation_for_exact_endpoint"


class ConcatenatedDeepSets(nn.Module):
    def __init__(self, context_dim):
        super().__init__()
        self.member = nn.Sequential(nn.Linear(2048 + 2 * len(P9) + 1, 64), nn.GELU(),
                                    nn.Linear(64, 32), nn.GELU())
        self.head = nn.Linear(32 + context_dim, len(P9))

    def forward(self, x_chem, has_chem, s_bio, m_bio, dose_uM, valid_mask, ctx_vec):
        del has_chem
        dose = torch.log10(dose_uM.clamp_min(1e-9)).unsqueeze(-1)
        features = torch.cat((x_chem, s_bio.masked_fill(~m_bio, 0), m_bio, dose), dim=-1)
        pooled = self.member(features).masked_fill(~valid_mask.unsqueeze(-1), 0).sum(dim=1)
        return self.head(torch.cat((pooled, ctx_vec), dim=-1))

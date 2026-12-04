"""Dual-branch encoding, symmetric drug interaction and masked supervision."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .dataset import P9


_BOTTLENECKS = {
    "dense_32": (32, 16, 0),
    "explicit_9": (len(P9), 4, 0),
    "explicit_9_plus_3": (len(P9) + 3, 4, 3),
}


@dataclass
class DBARConfig:
    chem_dim: int = 128
    bio_panel_dim: int = 9
    ctx_dim: int = 8
    latent_dim: int | None = None
    inter_rank: int | None = None
    num_endpoints: int = 9
    dropout: float = 0.15
    modality_dropout_p: float = 0.5
    huber_delta: float = 1.0
    use_interaction: bool = True       # False for B4a
    use_additive_backbone: bool = True  # False for B4b, including residual loss
    bottleneck_mode: str = "dense_32"
    free_channels: int | None = None

    def __post_init__(self):
        if self.bottleneck_mode not in _BOTTLENECKS:
            raise ValueError(f"unknown bottleneck mode {self.bottleneck_mode!r}")
        dim, rank, free = _BOTTLENECKS[self.bottleneck_mode]
        if self.latent_dim is None:
            self.latent_dim = dim
        if self.inter_rank is None:
            self.inter_rank = rank
        if self.free_channels is None:
            self.free_channels = free
        if self.free_channels != free:
            raise ValueError("free_channels must match the bottleneck mode")
        if self.explicit and (self.latent_dim, self.inter_rank, self.bio_panel_dim,
                              self.num_endpoints) != (dim, rank, len(P9), len(P9)):
            raise ValueError("explicit latent size, rank and panel widths must match the bottleneck mode")

    @property
    def explicit(self):
        return self.bottleneck_mode != "dense_32"


def _boolean_mask(mask, shape, name):
    if mask.shape != shape:
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(mask.shape)}")
    if mask.dtype != torch.bool and not torch.all((mask == 0) | (mask == 1)):
        raise ValueError(f"{name} must contain only binary indicators")
    return mask.bool()


class ChemBranchEncoder(nn.Module):
    def __init__(self, chem_dim, latent_dim, dropout=0.15, *, explicit=False):
        super().__init__()
        width = 32 if explicit else 64
        self.net = nn.Sequential(
            nn.LayerNorm(chem_dim),
            nn.Linear(chem_dim, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, latent_dim),
        )
        if not explicit:
            self.net.append(nn.LayerNorm(latent_dim))

    def forward(self, x_chem):
        return self.net(x_chem)


class BioAssayEncoder(nn.Module):
    def __init__(self, bio_panel_dim, latent_dim, dropout=0.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * bio_panel_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.confidence_gate = nn.Linear(bio_panel_dim, latent_dim)
        nn.init.constant_(self.confidence_gate.weight, -2.0)
        nn.init.zeros_(self.confidence_gate.bias)

    def forward(self, values, observed):
        indicators = observed.to(values.dtype)
        values = values.masked_fill(~observed, 0)
        latent = self.net(torch.cat((values, indicators), dim=-1))
        # Non-negative mask coefficients ensure more assay coverage raises trust.
        confidence = F.linear(
            indicators, F.softplus(self.confidence_gate.weight), self.confidence_gate.bias
        ).sigmoid()
        return latent, confidence


class DoseConditionedModulator(nn.Module):
    def __init__(self, latent_dim, *, explicit=False):
        super().__init__()
        width = 8 if explicit else 16
        self.mlp = nn.Sequential(nn.Linear(1, width), nn.Tanh(),
                                 nn.Linear(width, latent_dim, bias=not explicit))
        if not explicit:
            nn.init.constant_(self.mlp[-1].bias, 1.0)

    def forward(self, z, dose_uM, valid_mask):
        dose = dose_uM.masked_fill(~valid_mask, 0)
        if not torch.all(torch.isfinite(dose) & (dose >= 0)):
            raise ValueError("valid member doses must be finite and nonnegative (uM)")
        dose = dose.to(z.dtype)
        if not torch.isfinite(dose).all():
            raise ValueError("dose exceeds the model dtype range")
        stabilized_dose = dose + 1e-3
        log_dose = (stabilized_dose.log10() - 1).unsqueeze(-1)
        # The sigmoid is bounded. The continuous factor gives an exact zero at zero dose.
        gate = self.mlp(log_dose).sigmoid() * (dose / stabilized_dose).unsqueeze(-1)
        return (z * gate).masked_fill(~valid_mask.unsqueeze(-1), 0)


class SymmetricPairwiseInteraction(nn.Module):
    def __init__(self, latent_dim, inter_rank=16, dropout=0.15, *, explicit=False):
        super().__init__()
        self.proj_prod = nn.Linear(latent_dim, inter_rank, bias=False)
        self.proj_diff_attn = nn.Linear(latent_dim, inter_rank, bias=False)
        self.out_mlp = nn.Sequential(
            nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * inter_rank, latent_dim, bias=not explicit)
        )
        nn.init.zeros_(self.out_mlp[-1].weight)
        if not explicit:
            nn.init.zeros_(self.out_mlp[-1].bias)
        self.scale = 1.0 / math.sqrt(inter_rank)

    def forward(self, z_dosed, valid_mask):
        batch_size, members, latent_dim = z_dosed.shape
        if members < 2:
            return z_dosed.new_zeros(batch_size, latent_dim)

        left, right = torch.triu_indices(members, members, offset=1, device=z_dosed.device)
        pair_valid = valid_mask[:, left] & valid_mask[:, right]
        has_pair = pair_valid.any(dim=1, keepdim=True)
        product = self.proj_prod(z_dosed)
        difference = self.proj_diff_attn(z_dosed)
        lhs, rhs = difference[:, left], difference[:, right]
        scores = (lhs * rhs).sum(dim=-1) * self.scale
        scores = scores.masked_fill(~pair_valid & has_pair, -torch.inf)
        weights = scores.softmax(dim=1).masked_fill(~pair_valid, 0)
        pairs = torch.cat((product[:, left] * product[:, right], (lhs - rhs).abs()), dim=-1)
        pooled = (weights.unsqueeze(-1) * pairs).sum(dim=1)
        return self.out_mlp(pooled).masked_fill(~has_pair, 0)


class ConceptBioEncoder(nn.Module):
    """Anchor observed P9 values and infer the remaining channels from the mask."""

    def __init__(self, latent_dim):
        super().__init__()
        self.imputer = nn.Sequential(nn.Linear(2 * len(P9), 16), nn.GELU(),
                                     nn.Linear(16, latent_dim))
        self.anchor_scale = nn.Parameter(torch.full((len(P9),), math.log(math.expm1(1.0))))
        self.anchor_bias = nn.Parameter(torch.zeros(len(P9)))
        self.observed_logit = nn.Parameter(torch.full((len(P9),), math.log(0.85 / 0.15)))
        self.missing_logit = nn.Parameter(torch.zeros(latent_dim))

    def forward(self, values, observed):
        values = values.masked_fill(~observed, 0)
        mask = observed.to(values.dtype)
        imputed = self.imputer(torch.cat((values, mask), dim=-1))
        anchors = F.softplus(self.anchor_scale) * values + self.anchor_bias
        anchored = torch.where(observed, anchors, imputed[..., :len(P9)])
        coverage = mask.mean(dim=-1, keepdim=True)
        # Missing channels receive at most half the weight, proportional to coverage.
        alpha_miss = 0.5 * coverage * self.missing_logit.sigmoid()
        alpha = torch.where(observed, self.observed_logit.sigmoid(), alpha_miss[..., :len(P9)])
        return (torch.cat((anchored, imputed[..., len(P9):]), dim=-1),
                torch.cat((alpha, alpha_miss[..., len(P9):]), dim=-1))


class ConceptReadout(nn.Module):
    """Read each axis directly, with a positive context slope and sparse cross-axis mixing."""

    def __init__(self, latent_dim, ctx_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.slope = nn.Linear(ctx_dim, len(P9))
        self.background = nn.Linear(ctx_dim, len(P9))
        self.cross_axis = nn.Linear(latent_dim, len(P9), bias=False)
        nn.init.zeros_(self.slope.weight)
        nn.init.constant_(self.slope.bias, math.log(math.expm1(1.0)))
        nn.init.zeros_(self.background.weight)
        nn.init.zeros_(self.background.bias)
        nn.init.zeros_(self.cross_axis.weight)

    def forward(self, inputs):
        state, context = inputs[..., :self.latent_dim], inputs[..., self.latent_dim:]
        return (F.softplus(self.slope(context)) * state[..., :len(P9)]
                + self.background(context) + self.cross_axis(state))


class DBARNet(nn.Module):
    """Inputs are batch-first; the seven tensor arguments match the frozen plan."""

    def __init__(self, cfg: DBARConfig, aux_omics_dim: int = 64):
        super().__init__()
        self.cfg = cfg
        self.chem_encoder = ChemBranchEncoder(cfg.chem_dim, cfg.latent_dim, cfg.dropout,
                                              explicit=cfg.explicit)
        self.bio_encoder = (ConceptBioEncoder(cfg.latent_dim) if cfg.explicit
                            else BioAssayEncoder(cfg.bio_panel_dim, cfg.latent_dim))
        self.dose_modulator = DoseConditionedModulator(cfg.latent_dim, explicit=cfg.explicit)
        self.interaction = SymmetricPairwiseInteraction(
            cfg.latent_dim, cfg.inter_rank, cfg.dropout, explicit=cfg.explicit
        )
        context_width = cfg.latent_dim + cfg.ctx_dim
        self.panel_head = (
            ConceptReadout(cfg.latent_dim, cfg.ctx_dim) if cfg.explicit else nn.Sequential(
                nn.Linear(context_width, 32), nn.GELU(), nn.Linear(32, cfg.num_endpoints)
            )
        )
        self.potency_head = nn.Linear(cfg.latent_dim, cfg.bio_panel_dim)
        self.aux_omics_head = nn.Linear(context_width, aux_omics_dim)

    @property
    def concept_axes(self):
        """Names of the first nine latent axes in order."""
        return P9 if self.cfg.explicit else ()

    def interaction_factors(self):
        """Export a detached CPU copy of the product projection in latent-axis order."""
        return self.interaction.proj_prod.weight.detach().cpu().clone()

    def bio_single_readout(self, tensors, rows, axes):
        """Predict each requested single-member endpoint with its own bio input withheld."""
        values = tensors["s_bio"][rows, :1]
        observed = tensors["m_bio"][rows, :1].bool()
        indices = torch.arange(len(rows), device=rows.device)
        observed[indices, 0, axes] = False
        latent, _ = self.bio_encoder(values.masked_fill(~observed, 0), observed)
        dosed = self.dose_modulator(latent, tensors["dose_uM"][rows, :1],
                                   tensors["valid_mask"][rows, :1].bool())
        readout = self.panel_head(torch.cat((dosed[:, 0], tensors["ctx_vec"][rows]), dim=-1))
        return readout[indices, axes], observed[:, 0].any(dim=-1)

    def encode_members(self, x_chem, has_chem, s_bio, m_bio, eval_mode="chem_only",
                       *, valid_mask=None):
        if eval_mode not in ("chem_only", "bio_assisted", "train_dropout"):
            raise ValueError(f"unknown modality route {eval_mode!r}")
        if x_chem.ndim != 3 or x_chem.shape[-1] != self.cfg.chem_dim:
            raise ValueError("x_chem must have shape (batch, members, chem_dim)")
        member_shape = x_chem.shape[:2]
        bio_shape = (*member_shape, self.cfg.bio_panel_dim)
        if s_bio.shape != bio_shape:
            raise ValueError("s_bio must have shape (batch, members, bio_panel_dim)")
        has_chem = _boolean_mask(has_chem, member_shape, "has_chem")
        observed = _boolean_mask(m_bio, bio_shape, "m_bio")
        if valid_mask is None:
            valid_mask = torch.ones_like(has_chem)
        else:
            valid_mask = _boolean_mask(valid_mask, member_shape, "valid_mask")
        has_chem = has_chem & valid_mask
        observed = observed & valid_mask.unsqueeze(-1)
        has_bio = observed.any(dim=-1)

        if eval_mode == "chem_only":
            if (valid_mask & ~has_chem).any():
                raise ValueError("chem_only requires structure for every valid member")
        elif (valid_mask & ~(has_chem | has_bio)).any():
            raise ValueError("valid member has neither structure nor measured endpoints")

        chemistry = x_chem.masked_fill(~has_chem.unsqueeze(-1), 0)
        biology = s_bio.masked_fill(~observed, 0)
        if not torch.isfinite(chemistry).all() or not torch.isfinite(biology).all():
            raise ValueError("available structure features and observed assays must be finite")
        z_chem = self.chem_encoder(chemistry).masked_fill(~has_chem.unsqueeze(-1), 0)
        z_bio, alpha = self.bio_encoder(biology, observed)
        z_bio = z_bio.masked_fill(~has_bio.unsqueeze(-1), 0)

        if eval_mode == "chem_only":
            return z_chem, z_chem, z_bio
        if eval_mode == "train_dropout" and self.training:
            choose_chem = torch.rand_like(alpha[..., :1]) < self.cfg.modality_dropout_p
            both = torch.where(choose_chem, z_chem, z_bio)
        else:
            both = torch.lerp(z_chem, z_bio, alpha)
        routed = torch.where(has_bio.unsqueeze(-1), both, z_chem)
        routed = torch.where(has_chem.unsqueeze(-1), routed, z_bio)
        return routed, z_chem, z_bio

    def forward(self, x_chem, has_chem, s_bio, m_bio, dose_uM, valid_mask, ctx_vec,
                eval_mode="chem_only"):
        if x_chem.ndim != 3 or x_chem.shape[1] == 0:
            raise ValueError("x_chem must contain at least one member column")
        batch, members = x_chem.shape[:2]
        valid_mask = _boolean_mask(valid_mask, (batch, members), "valid_mask")
        if dose_uM.shape != (batch, members) or ctx_vec.shape != (batch, self.cfg.ctx_dim):
            raise ValueError("dose_uM and ctx_vec must match the batch and their configured widths")
        if not torch.isfinite(ctx_vec).all():
            raise ValueError("context features must be finite")

        z, z_chem, z_bio = self.encode_members(
            x_chem, has_chem, s_bio, m_bio, eval_mode, valid_mask=valid_mask
        )
        z_dosed = self.dose_modulator(z, dose_uM, valid_mask)
        z_add = z_dosed.sum(dim=1)
        active = valid_mask & (dose_uM > 0)
        delta_z = (
            self.interaction(z_dosed, active)
            if self.cfg.use_interaction else torch.zeros_like(z_add)
        )
        singleton = valid_mask.sum(dim=1, keepdim=True) == 1
        has_member = valid_mask.any(dim=1, keepdim=True)
        if self.cfg.use_additive_backbone:
            z_comb = z_add + delta_z
        else:
            # B4b regresses combinations from their interaction and retains single-drug anchors.
            z_comb = torch.where(singleton, z_add, delta_z)

        # The B4b combined head has no graph edge to the additive state.
        combined_state = delta_z if self.cfg.explicit and not self.cfg.use_additive_backbone else z_comb
        combined = torch.cat((combined_state, ctx_vec), dim=-1)
        member_input = torch.cat((z_dosed, ctx_vec[:, None, :].expand(-1, members, -1)), dim=-1)
        contributing = active if self.cfg.explicit else valid_mask
        y_members = self.panel_head(member_input).masked_fill(~contributing.unsqueeze(-1), 0)
        y_aux_members = self.aux_omics_head(member_input).masked_fill(~contributing.unsqueeze(-1), 0)
        y_add = y_members.sum(dim=1)
        y_aux_add = y_aux_members.sum(dim=1)
        # Keep the singleton readout exact even across different matrix batch shapes.
        y_comb = torch.where(singleton, y_add, self.panel_head(combined)).masked_fill(~has_member, 0)
        y_aux = torch.where(singleton, y_aux_add, self.aux_omics_head(combined)).masked_fill(~has_member, 0)

        both_valid = valid_mask & has_chem.bool() & m_bio.bool().any(dim=-1)
        diff = z_chem[both_valid] - z_bio[both_valid].detach()
        if self.cfg.explicit:
            concept_diff = diff[..., :len(P9)]
            weights = torch.ones_like(concept_diff).masked_fill(~m_bio[both_valid].bool(), 0.2)
            loss_align = (concept_diff.square() * weights).sum() / weights.sum().clamp_min(1)
        else:
            loss_align = diff.square().sum(dim=-1).sum() / both_valid.sum().clamp_min(1)
        return {
            "y_comb": y_comb,
            "y_members": y_members,
            "y_add_pred": y_add,
            "delta_y_pred": y_comb - y_add,
            "y_aux_omics": y_aux,
            "y_aux_members": y_aux_members,
            "y_aux_add_pred": y_aux_add,
            "delta_y_aux_pred": y_aux - y_aux_add,
            "potency_pred": self.potency_head(z_chem).masked_fill(
                ~(valid_mask & has_chem.bool()).unsqueeze(-1), 0
            ),
            "z_dosed": z_dosed,
            "z_add": z_add,
            "z_comb": z_comb,
            "delta_z": delta_z,
            "loss_align": loss_align,
        }

    def losses(self, outputs, **supervision):
        """Compute channel losses using the model's Huber scale and ablation settings."""
        channels = supervised_losses(
            outputs, delta=self.cfg.huber_delta,
            use_residual=self.cfg.use_additive_backbone, **supervision
        )
        if self.cfg.explicit:
            channels["cross_axis_l1"] = 1e-4 * self.panel_head.cross_axis.weight.abs().sum()
        return channels


class ConceptBottleneckDBARNet(DBARNet):
    """DBAR with a named P9 bottleneck and optional extra latent channels."""

    def __init__(self, cfg: DBARConfig | None = None, aux_omics_dim: int = 64):
        cfg = DBARConfig(bottleneck_mode="explicit_9") if cfg is None else cfg
        if not cfg.explicit:
            raise ValueError("ConceptBottleneckDBARNet requires an explicit bottleneck mode")
        super().__init__(cfg, aux_omics_dim)


def masked_huber_loss(pred, target, mask, delta=1.0):
    """Reduce over observed entries. An empty mask gives differentiable zero."""
    if target.shape != pred.shape:
        raise ValueError("target and prediction shapes must agree")
    observed = _boolean_mask(mask, pred.shape, "observation mask")
    pred_observed, target_observed = pred[observed], target[observed]
    if not torch.isfinite(target_observed).all():
        raise ValueError("observed Huber targets must be finite")
    dtype = torch.promote_types(pred_observed.dtype, target_observed.dtype)
    total = F.huber_loss(
        pred_observed.to(dtype), target_observed.to(dtype), reduction="sum", delta=delta
    )
    return total / observed.sum().clamp_min(1)


def paired_residual_target(combined, combined_mask, members, member_mask, valid_mask,
                           qualified_mask):
    """Build log2FC differences from QC-qualified, condition-matched Tier-A/B references.

    Inputs have shapes (B, K), (B, M, K), and (B, M) for endpoints,
    member endpoints, and member validity respectively. The data layer supplies
    the endpoint-level qualification from matched study, conditions and tier.
    """
    if (combined.ndim != 2 or members.ndim != 3
            or combined.shape != (members.shape[0], members.shape[2])):
        raise ValueError("combined and member endpoints must have shapes (B, K) and (B, M, K)")
    combined_mask = _boolean_mask(combined_mask, combined.shape, "combined_mask")
    member_mask = _boolean_mask(member_mask, members.shape, "member_mask")
    valid = _boolean_mask(valid_mask, members.shape[:2], "valid_mask")
    qualified = _boolean_mask(qualified_mask, combined.shape, "qualified_mask")
    matched = (member_mask | ~valid.unsqueeze(-1)).all(dim=1)
    observed = combined_mask & matched & qualified & (valid.sum(dim=1, keepdim=True) >= 2)
    used_members = valid.unsqueeze(-1) & observed.unsqueeze(1)
    difference = combined.masked_fill(~observed, 0) - members.masked_fill(~used_members, 0).sum(dim=1)
    return difference, observed


def supervised_losses(outputs, *, single=None, potency=None, combined=None, aux=None,
                      core_residual=None, aux_residual=None, delta=1.0, use_residual=True):
    """Return independent Huber channels and alignment for stage-specific weighting.

    Absolute supervision takes (targets, mask), with masks already restricted to
    their corresponding scales and records. Residual supervision also takes
    (targets, mask), as constructed by paired_residual_target.
    """
    channels = (
        ("single", "y_comb", single),
        ("potency", "potency_pred", potency),
        ("combined", "y_comb", combined),
        ("aux", "y_aux_omics", aux),
        ("core_residual", "delta_y_pred", core_residual if use_residual else None),
        ("aux_residual", "delta_y_aux_pred", aux_residual if use_residual else None),
    )
    losses = {"align": outputs["loss_align"]}
    for name, key, supervision in channels:
        prediction = outputs[key]
        losses[name] = (
            prediction.reshape(-1)[:0].sum()
            if supervision is None else masked_huber_loss(prediction, *supervision, delta=delta)
        )
    return losses

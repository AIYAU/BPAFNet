"""Task-level metacognitive fusion for the ORIGINAL DBEDML branches.

The gate uses prediction reliability/disagreement statistics, without query
labels or a Bayesian prototype. Its output replaces the single original fusion
coefficient in predictions and in the existing loss combination. No auxiliary
objective is introduced.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class MetaCognitiveFusion(nn.Module):
    # Four statistics per branch plus cross-branch JS divergence and agreement.
    STAT_NAMES = (
        'ew_entropy', 'fw_entropy', 'ew_confidence', 'fw_confidence',
        'ew_margin', 'fw_margin', 'ew_unknown_prob', 'fw_unknown_prob',
        'js_divergence', 'prediction_agreement',
    )
    FEATURE_NAMES = tuple('mean_' + name for name in STAT_NAMES) + tuple(
        'std_' + name for name in STAT_NAMES)

    def __init__(self, initial_weight=0.40, hidden_dim=16):
        super().__init__()
        if hidden_dim < 1:
            raise ValueError('meta_hidden_dim must be positive.')
        if not math.isfinite(initial_weight) or not 0. < initial_weight < 1.:
            raise ValueError('Adaptive fusion requires 0 < fusion_weight < 1.')
        self.gate = nn.Sequential(
            nn.Linear(len(self.FEATURE_NAMES), hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1))
        # Begin with the original constant fusion, then learn task dependence.
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias,
                          math.log(initial_weight / (1. - initial_weight)))

    def reliability_features(self, emb_scores, spa_scores):
        if len(emb_scores) != 2 or len(spa_scores) != 2:
            raise ValueError('Expected query/open logits for each branch.')
        classes = emb_scores[0].shape[-1]
        if classes < 2:
            raise ValueError('Expected known classes and an unknown class.')
        emb_parts, spa_parts = [], []
        for emb, spa in zip(emb_scores, spa_scores):
            if emb.shape[-1] != classes or spa.shape[-1] != classes:
                raise ValueError('EWB/FWB class counts differ.')
            if emb.numel() != spa.numel():
                raise ValueError('EWB/FWB prediction counts differ.')
            emb_parts.append(emb.detach().reshape(-1, classes))
            spa_parts.append(spa.detach().reshape(-1, classes))
        emb = torch.cat(emb_parts, dim=0)
        spa = torch.cat(spa_parts, dim=0)
        if emb.shape[0] == 0:
            raise ValueError('Cannot fuse empty predictions.')
        p, q = F.softmax(emb, dim=-1), F.softmax(spa, dim=-1)
        tiny = torch.finfo(p.dtype).tiny
        p_log = p.clamp_min(tiny).log()
        q_log = q.clamp_min(tiny).log()
        p_top, q_top = p.topk(2, dim=-1).values, q.topk(2, dim=-1).values
        midpoint = .5 * (p + q)
        midpoint_log = midpoint.clamp_min(tiny).log()
        js = .5 * ((p * (p_log - midpoint_log)).sum(-1) +
                   (q * (q_log - midpoint_log)).sum(-1)) / math.log(2.)
        statistics = torch.stack((
            -(p * p_log).sum(-1) / math.log(classes),
            -(q * q_log).sum(-1) / math.log(classes),
            p_top[:, 0], q_top[:, 0],
            p_top[:, 0] - p_top[:, 1], q_top[:, 0] - q_top[:, 1],
            p[:, -1], q[:, -1], js.clamp_min(0.),
            (p.argmax(-1) == q.argmax(-1)).to(p.dtype),
        ), dim=-1)
        mean = statistics.mean(0)
        # Population dispersion remains finite even for a single prediction.
        std = (statistics - mean).square().mean(0).sqrt()
        return torch.cat((mean, std), dim=-1)

    def forward(self, emb_scores, spa_scores):
        features = self.reliability_features(emb_scores, spa_scores)
        # One task-level FWB weight; EWB weight is its complement.
        weight = torch.sigmoid(self.gate(features)).squeeze(-1)
        return weight, features

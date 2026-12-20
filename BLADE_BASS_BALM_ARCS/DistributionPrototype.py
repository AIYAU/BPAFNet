"""Support-anchored diagonal-Gaussian refinement (transductive, label-free).

Feature covariance describes sample spread, NOT Bayesian prototype uncertainty.
No state survives a forward call; query order/group identities are never used.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def add_distribution_args(parser):
    switch = parser.add_mutually_exclusive_group()
    switch.add_argument('--use_distribution_refine', dest='use_distribution_refine', action='store_true')
    switch.add_argument('--no_distribution_refine', dest='use_distribution_refine', action='store_false')
    parser.set_defaults(use_distribution_refine=True)
    parser.add_argument('--dpr_strength', type=float, default=0.2)
    parser.add_argument('--dpr_confidence', type=float, default=0.7)
    parser.add_argument('--dpr_margin', type=float, default=0.15)
    parser.add_argument('--dpr_max_unknown', type=float, default=0.2)
    parser.add_argument('--dpr_anchor', type=float, default=5.0)
    parser.add_argument('--dpr_min_mass', type=float, default=1.0)
    parser.add_argument('--dpr_warmup', type=int, default=100)


def resolve_distribution_args(args, parser):
    # Existing explicit baseline/BPU-only/meta-only modes remain unmodified.
    if args.use_distribution_refine is None:
        args.use_distribution_refine = args.run_mode == 'combined'
    for name in ('dpr_strength', 'dpr_confidence', 'dpr_margin', 'dpr_max_unknown'):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 <= value <= 1:
            parser.error(name + ' must be finite and in [0,1]')
    for name in ('dpr_anchor', 'dpr_min_mass'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(name + ' must be finite and positive')
    if args.dpr_warmup < 0:
        parser.error('dpr_warmup must be nonnegative')


class DistributionPrototypeRefiner(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.strength = getattr(params, 'dpr_strength', .2)
        self.confidence = getattr(params, 'dpr_confidence', .7)
        self.margin = getattr(params, 'dpr_margin', .15)
        self.max_unknown = getattr(params, 'dpr_max_unknown', .2)
        self.anchor_weight = getattr(params, 'dpr_anchor', 5.)
        self.min_mass = getattr(params, 'dpr_min_mass', 1.)
        self.warmup = getattr(params, 'dpr_warmup', 100)
        self.progress = 0
        self.last_stats = None

    def forward(self, support, calibrated, context, teacher_logits):
        """Inputs [B,C,K,D], [B,C,D], [B,Q,D], [B,Q,C+1].

        Assignment and confidence are detached. Gradients through the weighted
        context mean allow encoder training without differentiating pseudo labels.
        Empty/rejected context returns the original prototypes exactly.
        """
        b, c, shots, d = support.shape
        if calibrated.shape != (b, c, d) or teacher_logits.shape != (b, context.shape[1], c + 1):
            raise ValueError('Incompatible refinement input shapes')
        ramp = min(1., self.progress / max(1, self.warmup)) if self.training and self.warmup else 1.
        if context.shape[1] == 0 or self.strength == 0 or ramp == 0:
            self.last_stats = {'mass': calibrated.new_zeros(b, c), 'shift': calibrated.new_zeros(b, c)}
            return calibrated
        s = F.normalize(support, dim=-1)
        x = F.normalize(context, dim=-1)
        raw_mean = s.mean(2)
        with torch.no_grad():
            # Shrink low-shot diagonal covariance toward an isotropic prior.
            # At one shot, within-support variance is zero, so use 1/D.
            empirical = (s.detach() - raw_mean.detach().unsqueeze(2)).square().mean(2)
            shrink = shots / (shots + self.anchor_weight) if shots > 1 else 0.
            variance = (shrink * empirical + (1. - shrink) / d).clamp_min(1e-4)
            diff = x.detach().unsqueeze(2) - raw_mean.detach().unsqueeze(1)
            gaussian_logits = -.5 * (diff.square() / variance.unsqueeze(1) + variance.log().unsqueeze(1)).mean(-1)
            responsibilities = gaussian_logits.softmax(-1)
            probs = teacher_logits.detach().softmax(-1)
            confidence, winner = probs[..., :c].max(-1)
            other = probs.clone().scatter(-1, winner.unsqueeze(-1), -1.).max(-1).values
            agreement = winner == gaussian_logits.argmax(-1)
            keep = (agreement & (confidence >= self.confidence) &
                    (confidence - other >= self.margin) & (probs[..., -1] <= self.max_unknown))
            # Hard class gate avoids pulling every class toward the same samples;
            # Gaussian responsibilities and teacher confidence supply soft weights.
            weights = F.one_hot(winner, c).to(x.dtype) * responsibilities
            weights *= (keep.to(x.dtype) * confidence).unsqueeze(-1)
            mass = weights.sum(1)
        weighted = torch.bmm(weights.transpose(1, 2), x)
        posterior = ((shots + self.anchor_weight) * raw_mean + weighted) / (
            shots + self.anchor_weight + mass.unsqueeze(-1))
        # Transfer a bounded displacement from raw to calibrated coordinates.
        delta = posterior - raw_mean
        delta_norm = delta.norm(dim=-1, keepdim=True)
        delta = delta * (.25 / delta_norm.clamp_min(1e-8)).clamp(max=1.)
        candidate = calibrated + self.strength * ramp * calibrated.norm(dim=-1, keepdim=True).clamp_min(1e-8) * delta
        active = mass >= self.min_mass
        refined = torch.where(active.unsqueeze(-1), candidate, calibrated)
        self.last_stats = {'mass': mass.detach(), 'shift': (refined - calibrated).norm(dim=-1).detach()}
        return refined

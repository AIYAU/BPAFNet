"""Amortized diagonal Gaussian prototypes for the embedding-wise branch.

This is a learned prototype distribution with a variance regularizer, not an
exact Bayesian posterior or a claimed full ELBO implementation.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class BayesianPrototypeHead(nn.Module):
    def __init__(self, dim, hidden_dim=128, logvar_min=-6.0,
                 logvar_max=2.0, prior_std=0.1):
        super().__init__()
        if dim <= 0 or hidden_dim <= 0:
            raise ValueError('Prototype dimensions must be positive.')
        if not (0 < prior_std and math.isfinite(prior_std)):
            raise ValueError('proto_prior_std must be finite and positive.')
        prior_logvar = 2 * math.log(prior_std)
        if not (math.isfinite(logvar_min) and math.isfinite(logvar_max) and
                logvar_min < prior_logvar < logvar_max):
            raise ValueError('The prior log variance must lie inside the logvar bounds.')
        self.logvar_min = logvar_min
        self.logvar_max = logvar_max
        self.prior_logvar = prior_logvar
        # Shot count supplies information even when within-support variance is zero.
        self.var_head = nn.Sequential(
            nn.Linear(2 * dim + 1, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, dim))
        nn.init.normal_(self.var_head[-1].weight, std=1e-3)
        ratio = (prior_logvar - logvar_min) / (logvar_max - logvar_min)
        nn.init.constant_(self.var_head[-1].bias, math.log(ratio / (1 - ratio)))

    def forward(self, support, mu):
        # support [B,N,K,D], mu [B,N,D]; population dispersion is safe at K=1.
        if support.ndim != 4 or support.shape[2] < 1:
            raise ValueError('Expected nonempty support with shape [B,N,K,D].')
        if mu.shape != support.shape[:2] + support.shape[3:]:
            raise ValueError('Prototype mean and support dimensions do not match.')
        dispersion = (support - support.mean(2, keepdim=True)).square().mean(2)
        shot_info = mu.new_full((*mu.shape[:-1], 1), math.log(support.shape[2]))
        stats = torch.cat((mu, torch.log(dispersion + 1e-6), shot_info), -1)
        logvar = self.logvar_min + (self.logvar_max - self.logvar_min) * torch.sigmoid(self.var_head(stats))
        return mu, logvar

    def variance_regularizer(self, logvar):
        # KL[N(mu,diag(var)) || N(mu,prior_std^2 I)], averaged per dimension.
        # A shared center means this regulates variance only; it is not a full ELBO.
        delta = logvar - self.prior_logvar
        return 0.5 * (torch.expm1(delta) - delta).mean()


def sample_prototypes(mu, logvar, num_samples, eps=None):
    if num_samples < 1:
        raise ValueError('proto_mc_samples must be >= 1.')
    shape = (num_samples, *mu.shape)
    if eps is None:
        eps = torch.randn(shape, device=mu.device, dtype=mu.dtype)
    else:
        if eps.shape != shape:
            raise ValueError('MC noise shape does not match prototypes.')
        eps = eps.to(device=mu.device, dtype=mu.dtype)
    return mu.unsqueeze(0) + eps * (0.5 * logvar).exp().unsqueeze(0)


def predictive_statistics(logits):
    # logits [M,B,Q,N+1]. Mutual information describes prototype-induced
    # disagreement conditional on the learned encoder, not all model uncertainty.
    probs = F.softmax(logits, dim=-1)
    mean_probs = probs.mean(0)
    tiny = torch.finfo(probs.dtype).tiny
    entropy = -(mean_probs * mean_probs.clamp_min(tiny).log()).sum(-1)
    expected_entropy = -(probs * probs.clamp_min(tiny).log()).sum(-1).mean(0)
    return mean_probs, (entropy - expected_entropy).clamp_min(0), entropy

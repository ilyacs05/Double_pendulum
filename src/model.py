"""Politique TanhNormal, réseau acteur et réseau critique [Ch. 2, 4.2, 9.2-9.3]."""
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal

from src import config


class TanhNormal:
    """u ~ N(loc, scale), puis action = low + (high - low) * (tanh(u) + 1) / 2.

    L'action reste toujours dans [low, high]. On manipule aussi u (avant tanh) :
    le stocker à la collecte évite d'inverser tanh, ce qui est imprécis quand
    l'action sature (tanh(u) = 1 en float32 dès |u| ≈ 9).
    """

    def __init__(self, loc, scale, low, high):
        self.base = Normal(loc, scale)
        self.loc = loc
        self.low = low
        self.half_range = (high - low) / 2

    def squash(self, u):
        return self.low + self.half_range * (torch.tanh(u) + 1)

    @staticmethod
    def _log_abs_det_tanh(u):
        # log(1 - tanh(u)²) calculé de façon numériquement stable
        return 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))

    def log_prob_u(self, u):
        """log π(a|s) pour a = squash(u) : gaussienne + correction de tanh et de l'échelle [Ch. 2.3].
        Les composantes de l'action sont indépendantes : on somme les log-probabilités."""
        lp = self.base.log_prob(u) - self._log_abs_det_tanh(u) - torch.log(self.half_range)
        return lp.sum(-1)

    def sample(self):
        """Tirage sans gradient pour jouer : renvoie (action, u, log π_ancienne(a|s)) [Ch. 8.2 (a)]."""
        u = self.base.sample()
        return self.squash(u), u, self.log_prob_u(u)

    def entropy_estimate(self):
        """Pas de formule analytique : estimation H ≈ -log π(a) sur un tirage reparamétré [Ch. 2.4]."""
        return -self.log_prob_u(self.base.rsample())

    def deterministic_sample(self):
        """Action sans exploration (évaluation) : la moyenne μ écrasée par tanh."""
        return self.squash(self.loc)


def mlp(in_dim, out_dim):
    """in_dim -> 256 -> 256 -> 256 -> out_dim, activations Tanh [Ch. 9.2]."""
    return nn.Sequential(
        nn.Linear(in_dim, config.NUM_CELLS), nn.Tanh(),
        nn.Linear(config.NUM_CELLS, config.NUM_CELLS), nn.Tanh(),
        nn.Linear(config.NUM_CELLS, config.NUM_CELLS), nn.Tanh(),
        nn.Linear(config.NUM_CELLS, out_dim),
    )


def normal_param_extractor(x, scale_lb=1e-4):
    """Équivalent de NormalParamExtractor : coupe la sortie en (μ, σ) avec σ > 0.
    Le biais log(e - 1) donne softplus(0 + b) = 1, donc σ ≈ 1 au début [Ch. 2.2]."""
    loc, raw_scale = x.chunk(2, dim=-1)
    bias = math.log(math.expm1(1.0))
    scale = F.softplus(raw_scale + bias).clamp_min(scale_lb)
    return loc, scale


class Actor(nn.Module):
    """Réseau acteur π_θ(a|s) : état -> loi TanhNormal de l'action."""

    def __init__(self, obs_dim, act_dim, act_low, act_high):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim)   # moyenne ET écart-type
        # Buffers : suivent .to(device) et le state_dict, mais ne sont pas appris
        self.register_buffer("low", torch.as_tensor(act_low, dtype=torch.float32).clone())
        self.register_buffer("high", torch.as_tensor(act_high, dtype=torch.float32).clone())

    def dist(self, obs):
        loc, scale = normal_param_extractor(self.net(obs))
        return TanhNormal(loc, scale, self.low, self.high)


class Critic(nn.Module):
    """Réseau critique : état -> V(s), un seul nombre [Ch. 4.2]."""

    def __init__(self, obs_dim):
        super().__init__()
        self.net = mlp(obs_dim, 1)

    def forward(self, obs):
        return self.net(obs).squeeze(-1)


def build_models(env, device):
    actor = Actor(env.obs_dim, env.act_dim, env.act_low, env.act_high).to(device)
    critic = Critic(env.obs_dim).to(device)
    return actor, critic

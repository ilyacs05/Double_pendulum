"""Cœur de l'algorithme PPO : avantages GAE et perte clippée [Ch. 4-7]."""
import torch
import torch.nn.functional as F

from src import config


@torch.no_grad()   # avantages et cibles sont des constantes pour l'optimisation
def compute_gae(critic, data, gamma=config.GAMMA, lmbda=config.LMBDA):
    """GAE avec average_gae=True : renvoie (avantages normalisés, cibles du critique)."""
    values = critic(data["obs"])
    next_values = critic(data["next_obs"])

    # Erreur TD [Ch. 4.3] : (1 - terminated) coupe le futur seulement après une vraie chute ;
    # après une simple limite de temps, V(s_{t+1}) est conservé.
    deltas = data["rew"] + gamma * next_values * (1.0 - data["terminated"]) - values

    # Calcul à l'envers [Ch. 5.2] : A_t = δ_t + γλ (1 - done_t) A_{t+1}.
    # (1 - done) empêche de mélanger deux épisodes.
    adv = torch.zeros_like(deltas)
    running = torch.zeros((), device=deltas.device)
    for t in reversed(range(len(deltas))):
        running = deltas[t] + gamma * lmbda * (1.0 - data["done"][t]) * running
        adv[t] = running

    value_target = adv + values   # cible du critique, AVANT normalisation [Ch. 5.3]
    adv = (adv - adv.mean()) / adv.std().clamp_min(1e-8)
    return adv, value_target


def ppo_loss(actor, critic, obs, u, old_logp, adv, value_target):
    """Renvoie (perte de l'acteur, perte du critique, perte d'entropie) [Ch. 7]."""
    d = actor.dist(obs)
    ratio = (d.log_prob_u(u) - old_logp).exp()   # π_θ(a|s) / π_ancienne(a|s) [Ch. 6.2]

    # Objectif clippé [Ch. 6.3] : on garde le plus prudent des deux candidats
    surr1 = ratio * adv
    surr2 = ratio.clamp(1 - config.CLIP_EPS, 1 + config.CLIP_EPS) * adv
    loss_objective = -torch.min(surr1, surr2).mean()

    # Critique : perte de Huber entre V(s_t) et sa cible [Ch. 5.3]
    loss_critic = config.CRITIC_COEF * F.smooth_l1_loss(critic(obs), value_target)

    # Bonus d'entropie : freine l'effondrement de σ [Ch. 2.4]
    loss_entropy = -config.ENTROPY_COEF * d.entropy_estimate().mean()
    return loss_objective, loss_critic, loss_entropy

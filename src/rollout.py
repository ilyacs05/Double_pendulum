"""Collecte des transitions avec la politique actuelle (équivalent de SyncDataCollector) [Ch. 8.1]."""
from collections import defaultdict

import torch


class Collector:
    """Joue avec la politique figée et renvoie des lots de transitions.

    Comme SyncDataCollector, l'environnement n'est pas remis à zéro entre deux lots :
    un épisode commencé à la fin d'un lot continue au lot suivant. L'état courant est
    gardé ici, dans le collecteur, et l'évaluation utilise un autre environnement.
    """

    def __init__(self, env, actor, device):
        self.env = env
        self.actor = actor
        self.device = device
        self.obs = None   # état courant de l'épisode en cours

    @torch.no_grad()
    def collect(self, n_steps):
        if self.obs is None:
            self.obs = self.env.reset()

        buf = defaultdict(list)
        for _ in range(n_steps):
            obs = self.obs
            action, u, logp = self.actor.dist(obs.to(self.device)).sample()
            next_obs, reward, terminated, truncated = self.env.step(action)

            buf["obs"].append(obs)                                 # s_t
            buf["u"].append(u.cpu())                               # a_t avant tanh
            buf["logp"].append(logp.cpu())                         # log π_ancienne(a_t|s_t)
            buf["rew"].append(reward)                              # r_t
            buf["next_obs"].append(next_obs)                       # s_{t+1}
            buf["terminated"].append(float(terminated))            # vraie chute : plus de futur
            buf["done"].append(float(terminated or truncated))     # fin d'épisode
            buf["step_count"].append(self.env.step_count)

            self.obs = self.env.reset() if (terminated or truncated) else next_obs

        d = self.device
        return {
            "obs": torch.stack(buf["obs"]).to(d),           # (n, obs_dim)
            "u": torch.stack(buf["u"]).to(d),               # (n, act_dim)
            "logp": torch.stack(buf["logp"]).to(d),         # (n,)
            "rew": torch.tensor(buf["rew"], dtype=torch.float32, device=d),
            "next_obs": torch.stack(buf["next_obs"]).to(d),
            "terminated": torch.tensor(buf["terminated"], device=d),
            "done": torch.tensor(buf["done"], device=d),
            "step_count": torch.tensor(buf["step_count"]),
        }


@torch.no_grad()
def evaluate(env, actor, device, max_steps):
    """Joue un épisode avec l'action déterministe ; renvoie (gain total, récompense moyenne, nb de pas)."""
    obs = env.reset()
    rewards = []
    for _ in range(max_steps):
        action = actor.dist(obs.to(device)).deterministic_sample()
        obs, reward, terminated, truncated = env.step(action)
        rewards.append(reward)
        if terminated or truncated:
            break
    return float(sum(rewards)), float(sum(rewards) / len(rewards)), env.step_count

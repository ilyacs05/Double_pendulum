"""Environnement InvertedDoublePendulum + « transformations » du tutoriel [Ch. 1.3, 9.1].

ObservationNorm, DoubleToFloat et StepCounter de TorchRL sont réunis dans NormalizedEnv.
"""
import gymnasium as gym
import numpy as np
import torch

from src import config


def make_base_env(render_mode=None):
    """Crée InvertedDoublePendulum (v4 comme le tutoriel, v5 si v4 n'existe plus)."""
    errors = []
    for env_id in config.ENV_IDS:
        try:
            return gym.make(env_id, render_mode=render_mode)
        except Exception as e:     # version indisponible : on garde la cause et on essaie la suivante
            errors.append(f"{env_id}: {type(e).__name__}: {e}")
    raise RuntimeError(
        "Impossible de créer InvertedDoublePendulum (installe gymnasium[mujoco]).\n" + "\n".join(errors)
    )


class NormalizedEnv:
    """Normalise l'état (centrer-réduire), le passe en float32 et compte les pas de l'épisode."""

    def __init__(self, env, seed=config.SEED):
        self.env = env
        self.seed = seed
        self.obs_dim = env.observation_space.shape[0]   # 11 pour la v4 (9 pour la v5)
        self.act_dim = env.action_space.shape[0]        # 1 : la force sur le chariot
        self.act_low = torch.as_tensor(env.action_space.low, dtype=torch.float32)
        self.act_high = torch.as_tensor(env.action_space.high, dtype=torch.float32)
        # Normalisation identité tant que init_stats / load_stats n'a pas été appelé
        self.loc = torch.zeros(self.obs_dim)
        self.scale = torch.ones(self.obs_dim)
        self.step_count = 0
        self._seeded = False   # la graine ne se passe qu'au premier reset
        env.action_space.seed(seed)   # sinon action_space.sample() n'est pas reproductible

    def _reset_raw(self):
        if not self._seeded:
            self._seeded = True
            return self.env.reset(seed=self.seed)[0]
        return self.env.reset()[0]

    def init_stats(self, num_iter=config.NORM_INIT_STEPS):
        """Équivalent de ObservationNorm.init_stats : joue num_iter pas aléatoires et
        mesure la moyenne et l'écart-type de chaque composante de l'état."""
        observations = []
        obs = self._reset_raw()
        for _ in range(num_iter):
            observations.append(obs)
            obs, _, terminated, truncated, _ = self.env.step(self.env.action_space.sample())
            if terminated or truncated:
                obs = self._reset_raw()
        data = torch.as_tensor(np.array(observations), dtype=torch.float32)
        self.loc = data.mean(0)
        self.scale = data.std(0).clamp_min(1e-6)   # évite une division par 0

    def stats(self):
        return {"loc": self.loc.clone(), "scale": self.scale.clone()}

    def load_stats(self, stats):
        """Réutilise la normalisation d'un autre env (évaluation, rechargement d'un checkpoint)."""
        self.loc = stats["loc"].clone().float()
        self.scale = stats["scale"].clone().float()

    def _process(self, obs):
        obs = torch.as_tensor(obs, dtype=torch.float32)   # MuJoCo renvoie du float64
        return (obs - self.loc) / self.scale

    def reset(self):
        self.step_count = 0
        return self._process(self._reset_raw())

    def step(self, action):
        obs, reward, terminated, truncated, _ = self.env.step(action.detach().cpu().numpy())
        self.step_count += 1
        # terminated (vraie chute) et truncated (limite de temps) restent distincts :
        # ils ne jouent pas le même rôle dans l'erreur TD et le GAE [Ch. 9.5]
        return self._process(obs), float(reward), bool(terminated), bool(truncated)

    def close(self):
        self.env.close()


def make_env(seed=config.SEED, stats=None, render_mode=None):
    """Env prêt à l'emploi : normalisation estimée (stats=None) ou reprise d'un autre env."""
    env = NormalizedEnv(make_base_env(render_mode), seed=seed)
    if stats is None:
        env.init_stats()
    else:
        env.load_stats(stats)
    return env

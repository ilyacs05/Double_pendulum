"""Graine, sauvegarde / chargement des checkpoints et des résultats."""
import json
import random

import matplotlib
matplotlib.use("Agg")   # pas de fenêtre : les courbes sont écrites dans un fichier
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.env import make_env
from src.model import Actor, Critic


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_checkpoint(path, actor, critic, env, cfg, **extra):
    """Sauvegarde tout ce qu'il faut pour rejouer la politique : poids ET normalisation des états."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "obs_stats": env.stats(),
        "obs_dim": env.obs_dim,
        "act_dim": env.act_dim,
        "env_id": env.env.spec.id,
        "config": cfg,
        **extra,
    }, path)


def load_checkpoint(path, device, render_mode=None, seed=0):
    """Recrée env (même normalisation), acteur et critique depuis un checkpoint."""
    ckpt = torch.load(path, map_location=device)
    env = make_env(seed=seed, stats=ckpt["obs_stats"], render_mode=render_mode)
    if env.obs_dim != ckpt["obs_dim"]:
        raise RuntimeError(
            f"Le checkpoint a été entraîné sur {ckpt['env_id']} (état de taille {ckpt['obs_dim']}), "
            f"mais l'env créé est {env.env.spec.id} (taille {env.obs_dim})."
        )
    actor = Actor(env.obs_dim, env.act_dim, env.act_low, env.act_high).to(device)
    critic = Critic(env.obs_dim).to(device)
    actor.load_state_dict(ckpt["actor"])
    critic.load_state_dict(ckpt["critic"])
    actor.eval()
    critic.eval()
    return env, actor, critic, ckpt


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def plot_logs(logs, path):
    """Les 4 courbes du tutoriel."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes[0, 0].plot(logs["reward"])
    axes[0, 0].set_title("training rewards (average)")
    axes[0, 1].plot(logs["step_count"])
    axes[0, 1].set_title("Max step count (training)")
    axes[1, 0].plot(logs["eval_iter"], logs["eval_return"], marker="o")
    axes[1, 0].set_title("Return (test)")
    axes[1, 1].plot(logs["eval_iter"], logs["eval_step_count"], marker="o")
    axes[1, 1].set_title("Max step count (test)")
    for ax in axes.flat:
        ax.set_xlabel("itération")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

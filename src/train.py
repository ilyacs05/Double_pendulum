"""Entraînement PPO sur InvertedDoublePendulum [Ch. 8].

Lancement depuis la racine du projet :
    python -m src.train                       # 50 000 pas, comme le tutoriel
    python -m src.train --total-frames 1000000

Résultats dans runs/<date-heure>/ : config.json, logs.json, results.png,
ppo_best.pt (meilleure évaluation) et ppo_last.pt. Le meilleur checkpoint est
aussi copié dans models/ppo_double_pendule.pt.
"""
import argparse
import shutil
import time
from collections import defaultdict

import torch

from src import config
from src.env import make_env
from src.model import build_models
from src.ppo import compute_gae, ppo_loss
from src.rollout import Collector, evaluate
from src.utils import plot_logs, save_checkpoint, save_json, set_seed

try:
    from tqdm import tqdm   # barre de progression facultative
except ImportError:
    tqdm = None


def parse_args():
    p = argparse.ArgumentParser(description="PPO sur InvertedDoublePendulum")
    p.add_argument("--total-frames", type=int, default=config.TOTAL_FRAMES)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--device", default=config.DEVICE)
    p.add_argument("--run-name", default=None, help="nom du dossier dans runs/ (défaut : date-heure)")
    return p.parse_args()


def train(total_frames, seed, device, run_dir):
    set_seed(seed)
    device = torch.device(device)
    n_iters = total_frames // config.FRAMES_PER_BATCH

    env = make_env(seed=seed)
    # Env d'évaluation séparé, avec la MÊME normalisation : l'évaluation n'interrompt
    # plus l'épisode en cours du collecteur.
    eval_env = make_env(seed=seed + 1, stats=env.stats())
    actor, critic = build_models(env, device)
    collector = Collector(env, actor, device)

    # Un seul optimiseur pour les deux réseaux [Ch. 7], LR décroissant en cosinus [Ch. 8.2 (d)]
    params = list(actor.parameters()) + list(critic.parameters())
    optim = torch.optim.Adam(params, config.LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, n_iters, 0.0)

    cfg = {**config.as_dict(), "TOTAL_FRAMES": total_frames, "SEED": seed, "DEVICE": str(device),
           "ENV_ID": env.env.spec.id}
    save_json(run_dir / "config.json", cfg)

    logs = defaultdict(list)
    best_return = float("-inf")
    pbar = tqdm(total=n_iters * config.FRAMES_PER_BATCH) if tqdm else None
    eval_str = ""

    def checkpoint(name, i):
        save_checkpoint(run_dir / name, actor, critic, env, cfg, iteration=i + 1,
                        eval_return=logs["eval_return"][-1] if logs["eval_return"] else None)

    i = -1
    try:
        for i in range(n_iters):
            # 1. Collecter avec la politique actuelle, figée [Ch. 8.2 (a)]
            data = collector.collect(config.FRAMES_PER_BATCH)

            # 2-3. Avantages GAE puis plusieurs epochs sur les mêmes données [Ch. 8.2 (b-c)]
            losses = defaultdict(float)
            n_updates = 0
            for _ in range(config.NUM_EPOCHS):
                adv, value_target = compute_gae(critic, data)   # recalculé : le critique évolue
                perm = torch.randperm(config.FRAMES_PER_BATCH, device=device)
                for k in range(config.FRAMES_PER_BATCH // config.SUB_BATCH_SIZE):
                    idx = perm[k * config.SUB_BATCH_SIZE:(k + 1) * config.SUB_BATCH_SIZE]
                    l_obj, l_crit, l_ent = ppo_loss(
                        actor, critic, data["obs"][idx], data["u"][idx], data["logp"][idx],
                        adv[idx], value_target[idx],
                    )
                    loss = l_obj + l_crit + l_ent
                    optim.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, config.MAX_GRAD_NORM)
                    optim.step()
                    losses["loss_objective"] += l_obj.item()
                    losses["loss_critic"] += l_crit.item()
                    losses["loss_entropy"] += l_ent.item()
                    n_updates += 1

            # Journalisation
            logs["reward"].append(data["rew"].mean().item())
            logs["step_count"].append(int(data["step_count"].max()))
            logs["lr"].append(optim.param_groups[0]["lr"])
            for name, value in losses.items():
                logs[name].append(value / n_updates)

            # Évaluation déterministe toutes les EVAL_EVERY itérations ET à la dernière
            if i % config.EVAL_EVERY == 0 or i == n_iters - 1:
                ret, mean_r, steps = evaluate(eval_env, actor, device, config.EVAL_STEPS)
                logs["eval_iter"].append(i)
                logs["eval_return"].append(ret)
                logs["eval_reward"].append(mean_r)
                logs["eval_step_count"].append(steps)
                eval_str = f"eval return: {ret:.1f} (init: {logs['eval_return'][0]:.1f}), eval steps: {steps}"
                if ret > best_return:
                    best_return = ret
                    checkpoint("ppo_best.pt", i)

            desc = (f"{eval_str}, average reward={logs['reward'][-1]:.4f}, "
                    f"step count (max): {logs['step_count'][-1]}, lr: {logs['lr'][-1]:.2e}")
            if pbar:
                pbar.update(config.FRAMES_PER_BATCH)
                pbar.set_description(desc)
            else:
                print(f"[{(i + 1) * config.FRAMES_PER_BATCH}/{n_iters * config.FRAMES_PER_BATCH}] {desc}")

            save_json(run_dir / "logs.json", logs)   # à chaque itération : rien n'est perdu en cas d'arrêt
            scheduler.step()
            # 4. Les données sont jetées : PPO est on-policy [Ch. 8.4]

    except KeyboardInterrupt:
        print("\nInterrompu : sauvegarde de l'état actuel.")
    finally:
        if pbar:
            pbar.close()
        env.close()
        eval_env.close()

    if i >= 0:
        checkpoint("ppo_last.pt", i)
        save_json(run_dir / "logs.json", logs)
        if logs["eval_iter"]:
            plot_logs(logs, run_dir / "results.png")
    return logs, best_return


def main():
    args = parse_args()
    run_dir = config.RUNS_DIR / (args.run_name or time.strftime("%Y%m%d-%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Résultats dans {run_dir}")

    logs, best_return = train(args.total_frames, args.seed, args.device, run_dir)

    best = run_dir / "ppo_best.pt"
    if best.exists():
        config.MODELS_DIR.mkdir(exist_ok=True)
        shutil.copy(best, config.MODELS_DIR / "ppo_double_pendule.pt")
        print(f"Meilleur gain d'évaluation : {best_return:.1f} -> models/ppo_double_pendule.pt")


if __name__ == "__main__":
    main()

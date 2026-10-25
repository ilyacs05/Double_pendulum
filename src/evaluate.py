"""Recharge un checkpoint et rejoue la politique sans exploration.

    python -m src.evaluate                                  # models/ppo_double_pendule.pt, 5 épisodes
    python -m src.evaluate --checkpoint runs/<run>/ppo_last.pt --episodes 10
    python -m src.evaluate --render                         # fenêtre MuJoCo
"""
import argparse
from pathlib import Path

from src import config
from src.rollout import evaluate
from src.utils import load_checkpoint, set_seed


def main():
    p = argparse.ArgumentParser(description="Évaluer une politique PPO entraînée")
    p.add_argument("--checkpoint", type=Path, default=config.MODELS_DIR / "ppo_double_pendule.pt")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=config.SEED + 100)
    p.add_argument("--device", default=config.DEVICE)
    p.add_argument("--render", action="store_true", help="affiche la simulation")
    args = p.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"Checkpoint introuvable : {args.checkpoint} (lance d'abord python -m src.train)")

    set_seed(args.seed)
    env, actor, _, ckpt = load_checkpoint(args.checkpoint, args.device, seed=args.seed,
                                          render_mode="human" if args.render else None)
    print(f"{args.checkpoint} : {ckpt['env_id']}, itération {ckpt.get('iteration')}")

    returns = []
    for ep in range(args.episodes):
        ret, _, steps = evaluate(env, actor, args.device, config.EVAL_STEPS)
        returns.append(ret)
        print(f"épisode {ep + 1}: gain = {ret:.1f}, pas = {steps}")
    env.close()
    print(f"moyenne sur {args.episodes} épisodes : {sum(returns) / len(returns):.1f}")


if __name__ == "__main__":
    main()

"""Visualisation pygame de la politique entraînée (ou non entraînée, pour comparer).

    python -m src.visualize                                  # models/ppo_double_pendule.pt
    python -m src.visualize --checkpoint runs/<run>/ppo_last.pt
    python -m src.visualize --untrained                      # réseau aléatoire : le « avant »

Touches : Espace = pause, R = nouvel épisode, ↑/↓ = vitesse, Échap = quitter.
Le dessin est fait à partir de l'état MuJoCo (position du chariot, angles des deux barres).
"""
import argparse
import math
from collections import deque
from pathlib import Path

import numpy as np
import pygame
import torch

from src import config
from src.env import make_env
from src.model import build_models
from src.utils import load_checkpoint, set_seed

# --- Dimensions du modèle MuJoCo (inverted_double_pendulum.xml)
POLE_LEN = 0.6                  # longueur de chaque barre (m)
CART_W, CART_H = 0.2, 0.1       # taille du chariot (m)

# --- Fenêtre
WIDTH, HEIGHT = 1000, 640
PX_PER_M = 260                  # échelle : pixels par mètre
GROUND_Y = HEIGHT - 170         # ordonnée du rail à l'écran
SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0)

BG = (245, 246, 248)
INK = (40, 44, 52)
MUTED = (140, 146, 156)
RAIL = (190, 194, 202)
CART = (60, 90, 160)
POLE1 = (220, 120, 40)
POLE2 = (200, 70, 60)
TRAIL = (200, 70, 60)
OK = (46, 140, 80)
FAIL = (200, 60, 60)


def to_screen(x, z):
    return int(WIDTH / 2 + x * PX_PER_M), int(GROUND_Y - z * PX_PER_M)


def thick_line(screen, color, p1, p2, width):
    """Segment épais aux extrémités arrondies (pygame.draw.line crénèle les traits épais)."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    norm = math.hypot(dx, dy) or 1.0
    ox, oy = -dy / norm * width / 2, dx / norm * width / 2
    pygame.draw.polygon(screen, color, [(p1[0] + ox, p1[1] + oy), (p2[0] + ox, p2[1] + oy),
                                        (p2[0] - ox, p2[1] - oy), (p1[0] - ox, p1[1] - oy)])
    for p in (p1, p2):
        pygame.draw.circle(screen, color, p, width // 2)


def blend(color, t):
    """Mélange color avec le fond : t = 0 -> fond, t = 1 -> couleur pleine."""
    return tuple(int(b + (c - b) * t) for c, b in zip(color, BG))


def pendulum_points(qpos):
    """(chariot, articulation, bout) en coordonnées monde à partir de qpos = [x, θ1, θ2].
    θ1 est l'angle de la 1re barre par rapport à la verticale, θ2 celui de la 2e par rapport à la 1re."""
    x, t1, t2 = qpos
    joint = (x + POLE_LEN * math.sin(t1), POLE_LEN * math.cos(t1))
    tip = (joint[0] + POLE_LEN * math.sin(t1 + t2), joint[1] + POLE_LEN * math.cos(t1 + t2))
    return (x, 0.0), joint, tip


def draw_scene(screen, fonts, qpos, rail_range, trail, action, hud, fallen):
    screen.fill(BG)
    small, big = fonts

    # Rail et butées
    left, right = to_screen(rail_range[0] - CART_W / 2, 0), to_screen(rail_range[1] + CART_W / 2, 0)
    pygame.draw.line(screen, RAIL, left, right, 6)
    for end in (left, right):
        pygame.draw.line(screen, MUTED, (end[0], end[1] - 14), (end[0], end[1] + 14), 4)

    # Trace du bout du pendule, qui s'estompe avec le temps
    for k, p in enumerate(trail):
        t = (k + 1) / len(trail)
        pygame.draw.circle(screen, blend(TRAIL, 0.5 * t), to_screen(*p), 2 + int(2 * t))

    cart, joint, tip = pendulum_points(qpos)

    # Chariot
    cx, cy = to_screen(*cart)
    w, h = int(CART_W * PX_PER_M), int(CART_H * PX_PER_M)
    pygame.draw.rect(screen, CART, (cx - w // 2, cy - h // 2, w, h), border_radius=6)

    # Flèche de la force appliquée (action ∈ [-1, 1])
    if abs(action) > 1e-3:
        length = int(action * 90)
        y = cy + h // 2 + 22
        pygame.draw.line(screen, INK, (cx, y), (cx + length, y), 4)
        sign = 1 if length > 0 else -1
        tip_x = cx + length
        pygame.draw.polygon(screen, INK, [(tip_x + sign * 10, y), (tip_x, y - 7), (tip_x, y + 7)])

    # Barres et articulations
    j = to_screen(*joint)
    t = to_screen(*tip)
    thick_line(screen, POLE1, (cx, cy), j, 12)
    thick_line(screen, POLE2, j, t, 12)
    for p, r in (((cx, cy), 8), (j, 8), (t, 6)):
        pygame.draw.circle(screen, INK, p, r)

    # Hauteur limite : l'épisode s'arrête si le bout descend sous y = 1 (règle de l'env)
    limit_y = to_screen(0, 1.0)[1]
    for x0 in range(0, WIDTH, 24):
        pygame.draw.line(screen, RAIL, (x0, limit_y), (x0 + 12, limit_y), 1)
    label = small.render("hauteur limite (chute en dessous)", True, MUTED)
    screen.blit(label, (WIDTH - label.get_width() - 12, limit_y - 26))

    # Panneau d'informations
    lines = [
        hud["title"],
        f"épisode {hud['episode']}   pas {hud['steps']} / {config.EVAL_STEPS}   gain {hud['return']:.0f}",
        f"meilleur épisode : {hud['best']} pas   vitesse ×{hud['speed']:g}" + ("   [PAUSE]" if hud["paused"] else ""),
        f"force = {action:+.2f}",
    ]
    for k, line in enumerate(lines):
        screen.blit((big if k == 0 else small).render(line, True, INK if k < 3 else MUTED), (16, 14 + k * 26 + (6 if k else 0)))

    if fallen is not None:
        msg, color = ("TENU 1000 PAS !", OK) if fallen == "ok" else ("CHUTE", FAIL)
        surf = big.render(msg, True, color)
        screen.blit(surf, (WIDTH // 2 - surf.get_width() // 2, HEIGHT - 70))

    screen.blit(small.render("Espace : pause   R : recommencer   ↑/↓ : vitesse   Échap : quitter",
                             True, MUTED), (16, HEIGHT - 30))


def main():
    p = argparse.ArgumentParser(description="Voir le double pendule piloté par la politique PPO")
    p.add_argument("--checkpoint", type=Path, default=config.MODELS_DIR / "ppo_double_pendule.pt")
    p.add_argument("--untrained", action="store_true", help="réseau non entraîné, pour comparer")
    p.add_argument("--seed", type=int, default=config.SEED + 100)
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cpu")
    if args.untrained:
        env = make_env(seed=args.seed)
        actor, _ = build_models(env, device)
        title = "Politique NON entraînée"
    else:
        if not args.checkpoint.exists():
            raise SystemExit(f"Checkpoint introuvable : {args.checkpoint} (lance d'abord python -m src.train)")
        env, actor, _, ckpt = load_checkpoint(args.checkpoint, device, seed=args.seed)
        title = f"Politique entraînée — {args.checkpoint.name} (itération {ckpt.get('iteration')})"

    sim = env.env.unwrapped                  # accès à l'état MuJoCo (qpos) pour le dessin
    rail_range = sim.model.jnt_range[0]      # [-1, 1] : course du chariot
    sim_fps = 1.0 / sim.dt                   # pas de simulation par seconde en temps réel

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("PPO — double pendule inversé")
    fonts = (pygame.font.SysFont("segoeui,arial", 18), pygame.font.SysFont("segoeui,arial", 24, bold=True))
    clock = pygame.time.Clock()

    speed_idx = SPEEDS.index(1.0)
    paused = False
    episode, best = 0, 0
    trail = deque(maxlen=60)

    def new_episode():
        nonlocal episode
        episode += 1
        trail.clear()
        return env.reset(), 0.0, None

    obs, ep_return, fallen = new_episode()
    action_value = 0.0
    fallen_at = 0
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    obs, ep_return, fallen = new_episode()
                elif event.key == pygame.K_UP:
                    speed_idx = min(speed_idx + 1, len(SPEEDS) - 1)
                elif event.key == pygame.K_DOWN:
                    speed_idx = max(speed_idx - 1, 0)

        if fallen is not None:
            # Fin d'épisode affichée ~1,5 s, puis on enchaîne
            if pygame.time.get_ticks() - fallen_at > 1500:
                obs, ep_return, fallen = new_episode()
        elif not paused:
            with torch.no_grad():
                action = actor.dist(obs.to(device)).deterministic_sample()
            obs, reward, terminated, truncated = env.step(action)
            action_value = float(action[0])
            ep_return += reward
            trail.append(pendulum_points(sim.data.qpos)[2])
            if terminated or truncated:
                best = max(best, env.step_count)
                fallen = "ok" if truncated and not terminated else "chute"
                fallen_at = pygame.time.get_ticks()

        hud = {"title": title, "episode": episode, "steps": env.step_count, "return": ep_return,
               "best": max(best, env.step_count), "speed": SPEEDS[speed_idx], "paused": paused}
        draw_scene(screen, fonts, np.array(sim.data.qpos), rail_range, trail, action_value, hud, fallen)
        pygame.display.flip()
        clock.tick(sim_fps * SPEEDS[speed_idx])

    env.close()
    pygame.quit()


if __name__ == "__main__":
    main()

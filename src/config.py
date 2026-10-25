"""Hyperparamètres et chemins du projet (identiques au tutoriel PyTorch PPO).

Ce module ne contient QUE des constantes : aucun effet de bord à l'import
(la graine est fixée dans train.py / evaluate.py via utils.set_seed).
"""
from pathlib import Path

# --- Chemins
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"   # checkpoints .pt (acteur, critique, normalisation)
RUNS_DIR = ROOT / "runs"       # un sous-dossier par entraînement : logs, courbes, config

# --- Environnement
ENV_IDS = ("InvertedDoublePendulum-v4", "InvertedDoublePendulum-v5")  # v4 comme le tutoriel, v5 en secours
NORM_INIT_STEPS = 1000   # pas aléatoires pour estimer moyenne / écart-type des états [Ch. 10.1]

# --- Matériel : un MLP minuscule et un seul simulateur CPU -> le CPU est plus rapide que le GPU
DEVICE = "cpu"

# --- Réseaux [Ch. 9.2]
NUM_CELLS = 256          # neurones par couche cachée (3 couches de 256)
LR = 3e-4                # taux d'apprentissage d'Adam, décroît en cosinus [Ch. 8.2 (d)]
MAX_GRAD_NORM = 1.0      # seuil du clipping du gradient [Ch. 7.2]

# --- Collecte des données [Ch. 8.1]
FRAMES_PER_BATCH = 1000  # pas de jeu collectés par itération
TOTAL_FRAMES = 50_000    # budget total : 50 itérations × 1000 pas (1M pour un vrai entraînement)

# --- PPO [Ch. 8.2 (c)]
SUB_BATCH_SIZE = 64      # taille d'un mini-lot
NUM_EPOCHS = 10          # passages sur les mêmes transitions
CLIP_EPS = 0.2           # ratio plafonné dans [0.8 ; 1.2] [Ch. 6.3]
GAMMA = 0.99             # importance du futur [Ch. 1.1]
LMBDA = 0.95             # λ de GAE : compromis biais / variance [Ch. 5.1]
ENTROPY_COEF = 1e-4      # poids du bonus d'entropie [Ch. 7]
CRITIC_COEF = 1.0        # poids de la perte du critique

# --- Évaluation (sans exploration)
EVAL_EVERY = 10          # une évaluation toutes les 10 itérations (+ une à la fin)
EVAL_STEPS = 1000        # horizon maximal d'un épisode d'évaluation
SEED = 0                 # graine pour la reproductibilité


def as_dict():
    """Toutes les constantes en MAJUSCULES, pour les sauvegarder avec les résultats."""
    return {k: (str(v) if isinstance(v, Path) else v)
            for k, v in globals().items() if k.isupper()}

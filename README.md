# PPO sur le double pendule inversé (PyTorch pur)

Réécriture en PyTorch, sans TorchRL, du
[tutoriel officiel PPO](https://docs.pytorch.org/tutorials/intermediate/reinforcement_ppo.html)
sur `InvertedDoublePendulum` (MuJoCo) : politique TanhNormal, critique, GAE,
objectif clippé, bonus d'entropie, LR en cosinus.

## Structure

```
Notebook/ppo_pytorch.ipynb  version pédagogique commentée pas à pas (autonome)
src/
  config.py     hyperparamètres et chemins
  env.py        création de l'env + normalisation des états (NormalizedEnv)
  model.py      loi TanhNormal, acteur, critique
  rollout.py    collecte des transitions (Collector) et évaluation déterministe
  ppo.py        avantages GAE et perte PPO
  utils.py      graine, checkpoints, JSON, courbes
  train.py      boucle d'entraînement (point d'entrée)
  evaluate.py   rejouer un checkpoint (point d'entrée)
  visualize.py  animation pygame de la politique (point d'entrée)
models/         meilleur modèle du dernier entraînement (non versionné)
runs/           un dossier par entraînement (non versionné)
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Entraîner

Depuis la racine du projet :

```bash
python -m src.train                          # 50 000 pas (réglage du tutoriel, quelques minutes sur CPU)
python -m src.train --total-frames 1000000   # vrai entraînement
```

Options : `--seed`, `--device` (CPU par défaut, plus rapide ici que le GPU), `--run-name`.
`Ctrl+C` arrête proprement et sauvegarde l'état courant.

Chaque entraînement écrit dans `runs/<date-heure>/` :

| fichier        | contenu                                                        |
|----------------|----------------------------------------------------------------|
| `config.json`  | hyperparamètres utilisés                                       |
| `logs.json`    | métriques par itération (mis à jour en continu)                |
| `results.png`  | les 4 courbes du tutoriel                                      |
| `ppo_best.pt`  | checkpoint de la meilleure évaluation                          |
| `ppo_last.pt`  | checkpoint de fin d'entraînement                               |

Le meilleur checkpoint est aussi copié dans `models/ppo_double_pendule.pt`.
Un checkpoint contient les poids de l'acteur et du critique **et** la
normalisation des états, indispensable pour rejouer la politique.

## Évaluer

```bash
python -m src.evaluate                                   # models/ppo_double_pendule.pt
python -m src.evaluate --checkpoint runs/<run>/ppo_last.pt --episodes 10
python -m src.evaluate --render                          # affiche la simulation
```

## Visualiser (pygame)

```bash
python -m src.visualize                                  # politique entraînée
python -m src.visualize --checkpoint runs/<run>/ppo_last.pt
python -m src.visualize --untrained                      # réseau non entraîné, pour comparer
```

Le chariot, les deux barres, la force appliquée et la trace du bout du pendule
sont dessinés en 2D ; les épisodes s'enchaînent automatiquement.
Touches : `Espace` pause, `R` nouvel épisode, `↑`/`↓` vitesse, `Échap` quitter.

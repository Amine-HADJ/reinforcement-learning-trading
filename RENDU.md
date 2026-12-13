# Projet RL : trading multi-actifs avec SAC et PPO

Groupe : Simon Yang, Amine Hadj, Mehdi Abd-Ali (CPE Lyon)

## Meilleur score

**1 015,79** : valeur finale moyenne du portefeuille (`portfolio_valuation`, capital initial 1 000), soit **+1,58 %** après frais.

- **Agent** : SAC (Stable-Baselines3), seuil de rééquilibrage de 30 points, décision toutes les 8 bougies, stop suiveur de 2 % activé après +3 %, `ent_coef="auto_0.01"`, 200 000 transitions. Configuration `stop2_activation3_interval8` de `sac_3_stop_suiveur_final.ipynb`.
- **Période** : test du 06/08/2025 au 29/08/2025, jamais utilisé pour entraîner ni pour choisir les réglages.
- **Calcul** : moyenne des 9 actifs pour chaque graine, puis moyenne des graines 0, 1 et 2 (1 001,16 ; 1 010,07 ; 1 036,15).
- **Références sur la même période** : Buy and Hold 1 034,50 ; cash 1 000 ; meilleur PPO (PPO-sym seuil 30) 999,63.

## Rapport WandB (public)

https://forge.coreweave.com/wandb/2vzh54v4bm-cpe-lyon-formation-continue/gold-trading-rl/reports/Rapport-RL-comparaison-de-SAC-et-PPO-pour-le-trading-multi-actifs--VmlldzoxODQzMzM2Nw?accessToken=qe5imuuo2kou8cojj63uv5tiav0ft4he2f9kxk9ld8y6fsncjazyuk056hewj7ut

## Rôle des fichiers

**Modules Python**

- `trading_common.py` : base commune à tous les notebooks (chargement des données, 11 features, découpage entraînement / validation / test, normalisation, environnements, récompense, évaluation et graphiques).
- `trailing_stop.py` : règles d'exécution du SAC final (décisions espacées et stop suiveur), appliquées à l'entraînement comme à l'évaluation.
- `sac_experiments.py` : catalogue et lancement de la campagne SAC de 24 configurations, puis évaluation de test.
- `ppo_actions.py` : PPO à actions symétriques (action entre −1 et 1, convertie en position entre 0 et 1).
- `render_sac_export.py` et `render_sac_server.py` : rejouer le SAC final et afficher ses épisodes (positions, stop) dans le renderer de gym-trading-env.
- `render_episodes.py` : rejouer sur la validation les modèles d'une expérience (utilisé pour PPO) et les afficher dans le même renderer.

**Notebooks (dans l'ordre des expériences)**

- `sac_1_comparaison.ipynb` : première comparaison SAC (3 configurations × 3 graines).
- `sac_2_campagne_24_configs.ipynb` : campagne SAC de 24 configurations, confirmation des 2 meilleures et premier test.
- `sac_3_stop_suiveur_final.ipynb` : décisions espacées et stop suiveur, confirmation et **test de la configuration au meilleur score**.
- `ppo_1_base.ipynb` : premier PPO (action entre 0 et 1).
- `ppo_2_symetrique.ipynb` : PPO à actions symétriques, seuil de 5 points.
- `ppo_3_symetrique_seuil30_final.ipynb` : PPO à actions symétriques, seuil de 30 points, et test final PPO.

**Documents**

- `experiences_sac.md` et `experiences_ppo.md` : bilans détaillés des expériences SAC et PPO.
- `requirements.txt` : dépendances Python.
- `RENDU.md` : ce fichier.

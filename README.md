# Trading multi-actifs

Un seul SAC apprend sur les neuf actifs du cours. Il choisit une proportion d’actif entre 0 et 1, avec un capital initial de 1 000 et les frais imposés. Chaque actif est ensuite évalué séparément, face à cash et Buy and Hold. Le notebook du second algorithme utilise la même préparation et la même évaluation.

## Installation

Python 3.12, depuis le dossier `Projet` :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Dans VS Code, ouvrir `Projet.ipynb` et sélectionner le noyau `.venv`. Placer les neuf fichiers du cours dans `data/`, puis exécuter les cellules dans l’ordre.

## Organisation

- `trading_common.py` : features, découpage, normalisation, environnements, récompense et évaluation.
- `Projet.ipynb` : configuration, entraînement et évaluations de SAC.
- `Autre_algo.ipynb` : notebook de départ pour le second algorithme.
- `Example-projet.ipynb` : exemple de l’enseignant.
- `requirements.txt` : versions des dépendances.
- `outputs/sac/train/` et `outputs/autre_algo/train/` : caches d’entraînement séparés, sans validation ni test.
- `models/<run_id>/` : modèle, normalisation, scores et graphique.
- `archives/` : anciennes versions, dont le notebook exécuté avant l’extraction du module.

## Travailler à deux

Les deux notebooks importent `trading_common.py`. Les fonctions communes ne sont pas recopiées :

| Fonction | Rôle |
| --- | --- |
| `prepare_data` | Construire les features, séparer les périodes et normaliser sur le train |
| `create_env` / `create_training_env` | Créer les environnements avec les mêmes frais, actions et récompense |
| `evaluate_all` | Comparer l’agent à cash et Buy and Hold sur les neuf actifs |
| `save_preprocessing` | Sauvegarder la normalisation et la configuration commune |
| `plot_results` | Afficher les rendements par actif |

`TradingConfig()` charge le protocole commun. Les dates, les frais, le seuil et la récompense se changent dans le module. Les hyperparamètres d’apprentissage restent dans le notebook de chaque algorithme.

Dans `Autre_algo.ipynb`, importer la classe choisie, renseigner `MODEL_CLASS`, `ALGORITHM` et `ALGO_CONFIG`, puis exécuter les cellules. La classe doit accepter des actions continues et proposer `predict(obs, deterministic=True)`, comme les algorithmes Stable-Baselines3. Tant que la classe n’est pas choisie, aucun entraînement n’est lancé.

Après une modification du module, redémarrer les noyaux des deux notebooks. Garder la même configuration commune pour comparer les algorithmes. WandB enregistre aussi l’empreinte du fichier partagé utilisé. Les CSV des nouveaux essais ont une colonne `agent`, qui désigne l’algorithme du run.

## Données et features

Les neuf fichiers sont utilisés : BTC, DOGE, ETH, AAPL, CAC40, EURUSD, GOLDUSD, S&P500 et STOXX50.

L’entraînement s’arrête avant le **22 avril 2025 à 03:00**. La validation va de cette date au **6 août 2025 à 19:00**, borne exclue. Le test commence ensuite et se termine le **29 août 2025 à 13:00**, dernière date commune aux neuf fichiers. Les dates proviennent des fichiers ; les horaires de cotation diffèrent selon l’actif.

Les 11 features sont les rendements sur 1 et 24 bougies, la volatilité sur 24, les écarts aux moyennes mobiles 24/72/168, le croisement 24/72, le RSI 14 et trois repères Fibonacci sur 72 bougies. La normalisation est calculée sur l’entraînement uniquement, puis figée pour la validation et le test.

## Réglages du premier essai

Les hyperparamètres SAC et le budget se modifient dans la cellule **Configuration** de `Projet.ipynb`. Le protocole commun vient de `TradingConfig` dans `trading_common.py`.

| Réglage | Valeur |
| --- | --- |
| Budget | 100 000 transitions |
| Épisode | 512 bougies, soit 511 transitions |
| Taux d’apprentissage | 0,0003 |
| Gamma | 0,99 |
| Buffer | 100 000 transitions |
| Début des mises à jour | 1 000 transitions |
| Mini-batch | 256 |
| Réseaux | Deux couches de 256 neurones |
| Tau | 0,005 |
| Fréquence / mises à jour | 1 / 1 |
| Entropie | Automatique |
| Seuil de rééquilibrage | 5 points, pendant l’entraînement et l’évaluation |
| Récompense | 100 × rendement logarithmique du portefeuille, frais inclus |
| Graine / calcul | 42 / CPU, un thread |

`MultiDatasetTradingEnv` change d’actif entre les épisodes. Les épisodes courts évitent de passer tout l’entraînement sur les séries les plus longues. Le nombre de transitions par actif est enregistré dans WandB.

## Nouveaux essais manuels

1. Mettre `RUN_TEST = False`.
2. Modifier un réglage dans `SAC_CONFIG` ou le budget `TOTAL_TIMESTEPS`.
3. Relancer les cellules d’entraînement puis de validation. Si le module commun change, redémarrer le noyau et repartir des imports.
4. Comparer les runs dans WandB. Chaque entraînement crée un nouveau modèle et un nouveau dossier.
5. Réserver le test à la configuration retenue.

Les paramètres modifiés ne changent pas les poids d’un ancien modèle. Pour recharger le modèle de cet essai :

```python
data = prepare_data("data", CONFIG,
                    normalization_path="models/k5p4gl97/normalization.json")
model = SAC.load("models/k5p4gl97/sac.zip", device="cpu")
```

Pour évaluer ce modèle après un redémarrage, utiliser aussi ses statistiques dans `normalization.json`, plutôt que recalculer une normalisation sur de nouvelles données.

## WandB

[Projet partagé](https://forge.coreweave.com/wandb/2vzh54v4bm-cpe-lyon-formation-continue/gold-trading-rl) - le nom historique est conservé.

Équipe : `2vzh54v4bm-cpe-lyon-formation-continue`. Chaque membre utilise son propre compte et sa propre clé. Le code enregistre les hyperparamètres, les features, les dates, les pertes, la couverture des actifs et les scores.

Run d’entraînement : [k5p4gl97](https://forge.coreweave.com/wandb/2vzh54v4bm-cpe-lyon-formation-continue/gold-trading-rl/runs/k5p4gl97).

## Résultats de validation

| Actif | Cash | Buy and Hold | SAC |
| --- | ---: | ---: | ---: |
| BTCUSD | 1000.00 | 1307.70 | 914.68 |
| DOGEEUR | 1000.00 | 1263.38 | 710.01 |
| ETHUSD | 1000.00 | 2326.38 | 1034.63 |
| AAPL | 1000.00 | 1079.01 | 948.80 |
| CAC40 | 1000.00 | 1055.70 | 979.05 |
| EURUSD | 1000.00 | 1009.95 | 950.10 |
| GOLDUSD | 1000.00 | 981.03 | 931.01 |
| S&P500 | 1000.00 | 1209.06 | 1049.64 |
| STOXX50 | 1000.00 | 1073.33 | 985.29 |
| **Moyenne** | **1000.00** | **1256.17** | **944.80** |

## Résultats du premier test

| Actif | Cash | Buy and Hold | SAC |
| --- | ---: | ---: | ---: |
| BTCUSD | 1000.00 | 945.61 | 961.21 |
| DOGEEUR | 1000.00 | 1041.20 | 852.06 |
| ETHUSD | 1000.00 | 1172.03 | 971.62 |
| AAPL | 1000.00 | 1089.13 | 1012.06 |
| CAC40 | 1000.00 | 1008.46 | 1006.06 |
| EURUSD | 1000.00 | 1000.17 | 982.09 |
| GOLDUSD | 1000.00 | 1015.09 | 985.91 |
| S&P500 | 1000.00 | 1023.80 | 1006.31 |
| STOXX50 | 1000.00 | 1014.96 | 997.40 |
| **Moyenne** | **1000.00** | **1034.50** | **974.97** |

Les scores sont des simulations indépendantes en base 1 000. Leur moyenne n’est pas un portefeuille combiné ni une conversion entre monnaies. Ce premier essai utilise une seule graine ; les essais suivants seront comparés sur la validation.

Modèle et sorties : `models/k5p4gl97/`. Les sorties exécutées avant l’extraction sont dans `archives/Projet_before_shared_module.ipynb`. Le notebook actif repart sans sorties. Le modèle Gold et ses résultats précédents sont conservés.

L’extraction du code commun a été vérifiée : mêmes features et données normalisées sur les neuf actifs, mêmes scores de validation avec le modèle sauvegardé. Un entraînement local court vérifie les appels du notebook ; il ne remplace pas l’essai de 100 000 transitions et ne produit pas de nouveau score de référence.

## Diagnostic du premier réglage

Un rejeu local sur la validation retrouve les scores sauvegardés. La variation de prix sur les positions réellement détenues contribue en moyenne à +73,72 ; les frais de rééquilibrage coûtent 128,92. Le résultat net est donc -55,20, soit une valeur finale moyenne de 944,80. Cette décomposition décrit les trajectoires exécutées, pas une stratégie alternative sans frais.

L’agent est exposé en moyenne à 34,09 % à l’actif et réalise environ 804 rééquilibrages par simulation. Sur DOGE, les frais atteignent 330,46 pour une valeur finale de 710,01.

Avec le même modèle figé, un contrôle des seuils donne :

| Seuil d’exécution | Valeur finale moyenne | Frais moyens | Rééquilibrages moyens |
| --- | ---: | ---: | ---: |
| 5 points | 944,80 | 128,92 | 804 |
| 10 points | 963,30 | 111,33 | 504 |
| 20 points | 993,56 | 81,22 | 245 |

Ces contrôles sont locaux, sur la validation uniquement. Ils ne réentraînent pas l’agent et ne changent pas le modèle courant. Une règle de 50 % investis au départ puis conservés atteint 1 128,15 sur cette période.

La somme des récompenses divisée par 100 correspond bien au logarithme du rapport des valeurs finale et initiale : aucune erreur de calcul de récompense n’a été observée. La réduction des frais est la première piste mesurée ; le budget d’apprentissage, l’entropie et gamma restent des hypothèses à comparer. Les prochains essais utiliseront la validation, avec `RUN_TEST = False`.

## Sources

- `index.pdf` et `Example-projet.ipynb`, fournis par Rémy Chaput.
- [SAC - Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/modules/sac.html).
- [Environnement multi-données](https://gym-trading-env.readthedocs.io/en/latest/multi_datasets.html), avec les adaptations du fork fourni.

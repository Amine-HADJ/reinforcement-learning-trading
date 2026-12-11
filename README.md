# Trading multi-actifs

Trois configurations SAC ont été entraînées et évaluées sur les neuf actifs du cours, chacune avec les graines 0, 1 et 2. Chaque modèle choisit une proportion d’actif entre 0 et 1, avec un capital initial de 1 000 et les frais imposés. Chaque actif est ensuite évalué séparément, face à cash et Buy and Hold. Le notebook du second algorithme utilise la même préparation et la même évaluation.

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
- `Projet.ipynb` : première comparaison SAC, trois configurations sur trois graines.
- `Experiences_SAC.ipynb` : campagne exploratoire de 24 configurations et confirmation des deux meilleures.
- `sac_experiments.py` : catalogue, entraînements, reprise et rapport de cette campagne.
- `Autre_algo.ipynb` : notebook de départ pour le second algorithme.
- `Example-projet.ipynb` : exemple de l’enseignant.
- `requirements.txt` : versions des dépendances.
- `outputs/sac/train/<configuration>/seed-*/` et `outputs/autre_algo/train/<configuration>/seed-*/` : caches d’entraînement séparés.
- `outputs/<experience>/` : chemins des neuf modèles, résultats par configuration et classement de validation.
- `models/<run_id>/` : modèle, normalisation, hyperparamètres réels et scores d’une graine.
- `archives/` : anciennes versions, dont le notebook exécuté avant l’extraction du module.

## Travailler à deux

Les deux notebooks importent `trading_common.py`. Les fonctions communes ne sont pas recopiées :

| Fonction | Rôle |
| --- | --- |
| `prepare_data` | Construire les features, séparer les périodes et normaliser sur le train |
| `create_env` / `create_training_env` | Créer les environnements avec les mêmes frais, actions et récompense |
| `evaluate_all` | Comparer un modèle à cash et Buy and Hold sur les neuf actifs |
| `evaluate_seeds` | Charger les trois modèles d’une configuration et calculer les moyennes et écarts-types |
| `trial_configs` / `rank_trials` | Vérifier les trois réglages distincts et les classer sur la validation |
| `save_preprocessing` | Sauvegarder la normalisation et la configuration commune |
| `plot_results` | Afficher les rendements par actif |

`TradingConfig()` charge le protocole commun. Les dates, les frais, le seuil et la récompense se changent dans le module. Les hyperparamètres d’apprentissage restent dans le notebook de chaque algorithme.

Dans `Autre_algo.ipynb`, importer la classe choisie, renseigner `MODEL_CLASS`, `ALGORITHM`, `ALGO_CONFIG` et les trois variantes de `ALGO_TRIALS`, puis exécuter les cellules. Les variantes sont à compléter par ton collègue pour PPO. La classe doit accepter des actions continues et proposer `predict(obs, deterministic=True)`, comme les algorithmes Stable-Baselines3. Tant que la classe n’est pas choisie, aucun entraînement n’est lancé.

Après une modification du module, redémarrer les noyaux des deux notebooks. Garder la même configuration commune pour comparer les algorithmes. WandB enregistre aussi l’empreinte du fichier partagé utilisé. Les CSV des nouveaux essais ont une colonne `agent`, qui désigne l’algorithme du run.

## Données et features

Les neuf fichiers sont utilisés : BTC, DOGE, ETH, AAPL, CAC40, EURUSD, GOLDUSD, S&P500 et STOXX50.

L’entraînement s’arrête avant le **22 avril 2025 à 03:00**. La validation va de cette date au **6 août 2025 à 19:00**, borne exclue. Le test commence ensuite et se termine le **29 août 2025 à 13:00**, dernière date commune aux neuf fichiers. Les dates proviennent des fichiers ; les horaires de cotation diffèrent selon l’actif.

Les 11 features sont les rendements sur 1 et 24 bougies, la volatilité sur 24, les écarts aux moyennes mobiles 24/72/168, le croisement 24/72, le RSI 14 et trois repères Fibonacci sur 72 bougies. La normalisation est calculée sur l’entraînement uniquement, puis figée pour la validation et le test.

## Comparaison SAC / PPO

Le budget convenu est de **3 configurations par algorithme**, chacune sur les graines **0, 1 et 2**, à **100 000 transitions cibles par graine**. Cela représente 9 entraînements et 900 000 transitions prévues par algorithme. Le nombre de transitions réellement exécutées est enregistré : PPO peut dépasser légèrement la cible en terminant son dernier rollout. Un budget en transitions identique n’implique pas un temps de calcul identique.

SAC part de `SAC_CONFIG` dans le notebook. Les trois variantes de `SAC_TRIALS` sont :

| Configuration | Taux d’apprentissage | Gamma |
| --- | ---: | ---: |
| `lr1e-4` | 0,0001 | 0,99 |
| `lr3e-4` | 0,0003 | 0,99 |
| `gamma0995` | 0,0001 | 0,995 |

Chaque variante change un seul réglage par rapport au point de départ. La campagne `sac-search-c4f98f2c` a évalué ces trois configurations sur leurs trois graines. Les autres paramètres restent identiques. PPO peut utiliser ses propres hyperparamètres, avec trois configurations distinctes à définir dans `Autre_algo.ipynb`.

Les deux algorithmes utilisent les mêmes données, features, normalisation, périodes, récompense, frais, limites de position, seuil d’exécution et trois graines. Le même budget de recherche est un critère d’équité ; il ne rend pas les coûts de calcul ni les mises à jour internes identiques. Les trois graines répètent un réglage et ne comptent pas comme trois configurations différentes.

Pour choisir un réglage, on calcule la moyenne des neuf capitaux finaux pour chaque graine, puis la moyenne et l’écart-type des trois scores obtenus. Le classement sélectionne la meilleure moyenne de validation, avec l’écart-type comme départage des égalités. La configuration retenue est commune aux neuf actifs ; on ne choisit pas la meilleure graine ni une configuration par actif. `comparison_validation.csv` conserve ce classement.

`RUN_TEST = False` reste la valeur par défaut. Une fois les choix figés, le test ne porte que sur les trois modèles de la configuration retenue pour chaque algorithme. Les tableaux historiques ci-dessous restent ceux du premier essai à une seule graine ; les résultats plus récents et les nouvelles expériences sont détaillés dans `experiences_sac.md`.

## Horizons et limites des scores

Les bornes calendaires de validation sont communes, avec environ 106 à 107 jours observés selon l’actif. Le nombre de bougies diffère, notamment avec les horaires de cotation :

| Actif | Bougies de validation | Bougies de test |
| --- | ---: | ---: |
| BTCUSD | 2 560 | 547 |
| DOGEEUR | 2 560 | 547 |
| ETHUSD | 2 560 | 547 |
| AAPL | 513 | 113 |
| CAC40 | 684 | 151 |
| EURUSD | 1 825 | 400 |
| GOLDUSD | 1 730 | 387 |
| S&P500 | 513 | 113 |
| STOXX50 | 657 | 151 |

Ces chiffres comptent les observations ; une simulation complète possède une transition de moins. BTC et AAPL couvrent environ 107 jours calendaires, avec une densité d’observations et des occasions de transaction différentes.

Le score global donne le même poids aux neuf actifs. C’est une moyenne de rendements cumulés sur leurs calendriers respectifs, sans annualisation ni pondération par bougie. Ce résumé n’est pas un portefeuille combiné ; il faut aussi présenter les résultats par actif. Le même protocole conserve la comparaison SAC/PPO sur chaque actif, sans supprimer l’hétérogénéité entre marchés.

Le test observé va du 6/7 août au 28/29 août 2025, soit environ 22 à 23 jours. Ce résultat décrit une courte période et ne suffit pas à établir une performance durable. Trois graines mesurent la variation de l’apprentissage sur les mêmes périodes, pas la robustesse à d’autres régimes de marché. Le test du premier essai SAC a déjà été consulté pendant le développement ; ce point doit aussi être indiqué dans le rapport. Les dates restent figées pour les prochaines comparaisons.

Les périodes exactes, leurs observations et leur durée calendaire sont affichées dans les notebooks et enregistrées dans la configuration WandB.

## Résultats récents et prochaines expériences

La campagne `sac-search-c4f98f2c` donne -3,28 % pour `lr3e-4`, -5,28 % pour `lr1e-4` et -6,34 % pour `gamma0995`, en moyenne sur les neuf actifs et les trois graines. Le meilleur réglage actuel reste inférieur à cash.

Un contrôle local, le 10 décembre 2026, rejoue les trois modèles `lr3e-4` sur la validation avec des seuils de rééquilibrage différents : -3,28 % à 0,05 ; -1,17 % à 0,10 ; +1,23 % à 0,20. À 0,20, les trois scores par graine sont +4,16 %, +0,80 % et -1,29 %. Les poids des modèles restent figés et le test final n’est pas évalué. Un réentraînement dans ces conditions reste à tester ; Buy and Hold atteint +25,62 % sur la même validation.

Le plan [Expériences SAC](experiences_sac.md) propose les essais d’entropie, d’horizon, d’amorçage, d’architecture et de taille de batch, avec une hypothèse par modification et une estimation de calcul fondée sur les durées des runs. Les fichiers de diagnostic sont dans `outputs/sac-diagnostic-20261210/`. Ces nouvelles recherches sont exploratoires ; leurs budgets seront distingués de la première comparaison SAC/PPO.

## Campagne SAC élargie

Ouvrir `Experiences_SAC.ipynb` pour tester les **24 configurations**, dont plusieurs croisements et des pénalités sur les pertes. Le catalogue garde les graines 0, 1, 2 et les neuf actifs.

Le tri utilise 50 000 transitions par graine ; les deux meilleurs réglages sont ensuite réentraînés à 200 000 transitions, soit **78 entraînements et 4,8 millions de transitions** au maximum prévu. L’extrapolation des durées précédentes donne 2 h 47 de calcul, avant les évaluations et variations de charge. Le budget de lancement est fixé à 3 h 30 par exécution ; le modèle en cours se termine. La campagne reprend les modèles déjà sauvegardés quand la cellule est relancée avec le même dossier.

Les résultats et le compte rendu sont enregistrés dans `outputs/sac-large-20261210/`. Les tableaux ajoutent frais, transactions, exposition et drawdown. Le classement attend les trois graines d’une configuration. `RUN_TEST = False` reste le défaut ; le test est réservé au meilleur réglage après les deux confirmations.

Les variantes qui pénalisent davantage les récompenses négatives modifient l’apprentissage, mais le score reste le rendement net du portefeuille. Cette recherche supplémentaire doit être distinguée de la première comparaison SAC/PPO et de son budget. Le [plan détaillé](experiences_sac.md) précise les hypothèses, les limites et la reprise.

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
2. Définir les trois variantes dans `SAC_TRIALS`, en conservant le budget convenu avec PPO.
3. Relancer les cellules d’entraînement puis de validation. Si le module commun change, redémarrer le noyau et repartir des imports.
4. Comparer le classement et les écarts-types de validation. Chaque configuration entraîne les trois graines ; les trois configurations forment une campagne.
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

Les nouveaux noms suivent `sac-lr1e-4-<empreinte>-train-seed-0` et `sac-lr1e-4-<empreinte>-validation-seed-0`. PPO utilise le même format. L’empreinte dépend des hyperparamètres effectifs, même si le nom manuel de la variante reste inchangé.

Chaque configuration a un `group` commun à ses trois entraînements et à leurs évaluations. `search_id` relie les trois groupes d’une campagne. `training_config.json` conserve les paramètres, la graine, le groupe, l’identifiant de configuration et les transitions réelles ; la validation reprend ces informations et l’identifiant du run d’entraînement. Les anciens runs WandB restent inchangés.

Run d’entraînement : [k5p4gl97](https://forge.coreweave.com/wandb/2vzh54v4bm-cpe-lyon-formation-continue/gold-trading-rl/runs/k5p4gl97).

## Premier SAC multi-actifs : validation à une graine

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

## Premier SAC multi-actifs : test à une graine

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

Modèle et sorties : `models/k5p4gl97/`. Les sorties exécutées avant l’extraction sont dans `archives/Projet_before_shared_module.ipynb`. Le notebook actif a depuis été exécuté pour la campagne à trois configurations. Le modèle Gold et ses résultats précédents sont conservés.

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
- [Conseils d’évaluation - Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html).
- [Environnement multi-données](https://gym-trading-env.readthedocs.io/en/latest/multi_datasets.html), avec les adaptations du fork fourni.

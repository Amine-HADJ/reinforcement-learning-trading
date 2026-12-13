# Expériences SAC — pistes à tester

Objectif : obtenir un rendement net positif sur la validation, avec un capital final supérieur à 1 000, puis mesurer le résultat sur le test final. La recherche d’un gain reste une expérience : les réglages ci-dessous ne garantissent pas la rentabilité.

## Point de départ vérifié le 10 décembre 2026

La campagne `sac-search-c4f98f2c` a entraîné trois configurations sur les graines 0, 1, 2, à 100 000 transitions chacune. Leurs moyennes sur les neuf actifs sont :

| Configuration | Capital moyen | Rendement moyen | Écart-type entre graines |
| --- | ---: | ---: | ---: |
| `lr3e-4` | 967,18 | -3,28 % | 1,91 point |
| `lr1e-4` | 947,17 | -5,28 % | 1,64 point |
| `gamma0995` | 936,63 | -6,34 % | 1,16 point |

Le meilleur point de départ mesuré est donc `learning_rate=3e-4`, `gamma=0.99`, `ent_coef="auto"`, deux couches de 256 neurones et un seuil de rééquilibrage de 0,05. Le coefficient d’entropie appris termine autour de 0,0061 pour ses trois graines. Sa valeur finale ne suffit pas à expliquer les décisions du modèle.

## Premier diagnostic : limiter les petits rééquilibrages

Un rejeu local des trois modèles `lr3e-4`, sans modifier leurs poids, mesure le comportement avec trois seuils d’exécution :

| Seuil | Capital final moyen | Rendement moyen | Frais moyens | Transactions moyennes | Écart-type des rendements entre graines |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0,05 | 967,18 | -3,28 % | 129,14 | 794 | 1,91 point |
| 0,10 | 988,28 | -1,17 % | 111,40 | 499 | 2,19 points |
| 0,20 | 1 012,25 | +1,23 % | 77,99 | 235 | 2,75 points |

Les valeurs sont les moyennes de neuf simulations indépendantes en base 1 000, puis des trois graines. Les transactions sont comptées lorsqu’un rééquilibrage prélève effectivement des frais. Elles ne constituent pas les transactions d’un portefeuille combinant les actifs.

Au seuil de 0,20, les rendements moyens des neuf actifs par graine sont **+4,16 %, +0,80 % et -1,29 %**. La moyenne est positive, mais une graine reste perdante. Buy and Hold atteint +25,62 % en moyenne sur la même validation : cette première amélioration reste en dessous de cette référence.

Ce contrôle change uniquement l’exécution pendant le rejeu de modèles entraînés avec le seuil 0,05. Il mesure une sensibilité à l’exécution ; un réentraînement avec le seuil 0,20 reste nécessaire pour tester l’apprentissage dans ces conditions. Le changement de seuil modifie aussi les positions et les observations suivantes : la différence de score ne se résume pas à retrancher les frais d’une trajectoire fixe.

Les frais du sujet restent à 0,1 %, les positions dans [0, 1] et la récompense à 100 × rendement logarithmique net. Les résultats d’origine au seuil 0,05 sont reproduits et l’identité de cumul des récompenses est vérifiée. Le test final n’a pas été évalué pendant ce diagnostic. Aucun nouveau modèle ni run WandB n’a été créé.

Traces : `outputs/sac-diagnostic-20261210/validation-diagnostics.csv`, `validation-seed-scores.csv` et `validation-summary.csv`. Les modèles viennent de `outputs/sac-search-c4f98f2c/models.json`, variante `lr3e-4`.

## Campagne élargie : 24 configurations

Le notebook `sac_2_campagne_24_configs.ipynb` lance la nouvelle campagne. Le catalogue est défini dans `sac_experiments.py` ; les features, les périodes et l’évaluation restent dans `trading_common.py`.

Le point de départ est `learning_rate=3e-4`, `gamma=0.99`, un réseau [256, 256], un batch de 256 et un seuil de 0,20. Les frais restent ceux du sujet. Le seuil 0,20 est un choix expérimental issu du diagnostic ; ses effets après réentraînement restent à mesurer.

| Configuration | Question | Modification par rapport à la référence |
| --- | --- | --- |
| `reference20` | Réentraîner avec un seuil de 20 points. | `Référence` |
| `seuil05` | Comparer au seuil initial de 5 points. | `{"rebalance_threshold": 0.05}` |
| `seuil10` | Mesurer un seuil intermédiaire. | `{"rebalance_threshold": 0.1}` |
| `seuil30` | Vérifier si un seuil plus élevé limite trop les décisions. | `{"rebalance_threshold": 0.3}` |
| `alpha_auto001` | Démarrer avec un poids d’entropie plus faible. | `{"ent_coef": "auto_0.01"}` |
| `alpha0001` | Fixer un faible poids d’entropie. | `{"ent_coef": 0.001}` |
| `alpha001` | Comparer à un poids d’entropie fixe plus élevé. | `{"ent_coef": 0.01}` |
| `entropie_cible_m2` | Tester une cible d’entropie plus basse. | `{"target_entropy": -2.0}` |
| `gamma095` | Donner davantage de poids aux gains proches. | `{"gamma": 0.95}` |
| `gamma098` | Tester un horizon intermédiaire. | `{"gamma": 0.98}` |
| `amorçage10000` | Collecter davantage de transitions avant les mises à jour. | `{"learning_starts": 10000}` |
| `batch128` | Mesurer l’effet d’un batch plus petit. | `{"batch_size": 128}` |
| `reseau64` | Réduire la capacité et le coût de calcul. | `{"policy_kwargs": {"net_arch": [64, 64]}}` |
| `reseau128` | Tester une capacité intermédiaire. | `{"policy_kwargs": {"net_arch": [128, 128]}}` |
| `tau001` | Actualiser plus vite les réseaux cibles. | `{"tau": 0.01}` |
| `pertes_x15` | Observer l’effet d’une pénalité accrue sur les pertes. | `{"loss_multiplier": 1.5}` |
| `pertes_x2` | Vérifier si une punition plus forte conduit au cash. | `{"loss_multiplier": 2.0}` |
| `lr1e4` | Réexaminer le taux plus faible avec le seuil de 20 points. | `{"learning_rate": 0.0001}` |
| `croise_auto_gamma098` | Croiser initialisation d’entropie et horizon. | `{"ent_coef": "auto_0.01", "gamma": 0.98}` |
| `croise_alpha_gamma095` | Croiser faible entropie et gains proches. | `{"ent_coef": 0.001, "gamma": 0.95}` |
| `croise_seuil30_auto` | Combiner un seuil élevé et une entropie initiale faible. | `{"ent_coef": "auto_0.01", "rebalance_threshold": 0.3}` |
| `croise_petit_amorcage` | Combiner petit réseau, collecte initiale et entropie. | `{"policy_kwargs": {"net_arch": [64, 64]}, "learning_starts": 10000, "ent_coef": "auto_0.01"}` |
| `croise_pertes_auto` | Mesurer la pénalité de perte avec une autre entropie. | `{"ent_coef": "auto_0.01", "loss_multiplier": 1.5}` |
| `croise_reseau_batch` | Croiser horizon, capacité et batch. | `{"gamma": 0.98, "policy_kwargs": {"net_arch": [128, 128]}, "batch_size": 128}` |

Les cas simples permettent d’isoler des effets. Les six cas `croise_...` testent des combinaisons choisies. Ce catalogue est une proposition de recherche adaptée au projet, pas une liste de valeurs optimales prescrites par la documentation.

## Deux budgets d’apprentissage

1. **Tri : 24 configurations × 3 graines × 50 000 transitions.** Cela donne 72 entraînements et 3,6 millions de transitions. Les scores sont calculés sur la même validation, avec le même poids pour chaque actif.
2. **Confirmation : 2 configurations × 3 graines × 200 000 transitions.** Les deux meilleures moyennes du tri sont réentraînées depuis zéro, avec un budget supérieur. Cela donne 6 entraînements et 1,2 million de transitions.

La campagne complète prévoit **78 entraînements et 4,8 millions de transitions**. La médiane des neuf runs précédents était de 209 secondes pour 100 000 transitions : environ **2 h 47 de calcul par extrapolation**, avant les évaluations, la synchronisation WandB et les variations de charge. Les réseaux plus petits et les batches différents modifient aussi cette durée.

`MAX_HOURS = 3.5` limite le lancement des modèles suivants. Le modèle déjà commencé termine son entraînement. Une campagne incomplète peut être reprise en relançant la cellule avec le même dossier ; les modèles sauvegardés sont réutilisés. Changer les données, le catalogue, les budgets ou le code demande un nouveau dossier pour éviter de mélanger les essais. La limite de temps peut être augmentée sans perdre la reprise.

Le tri court peut écarter un réglage qui apprend lentement. La confirmation utilise la même période de validation et ne constitue pas un nouveau jeu de données. Le budget, les graines et les étapes doivent accompagner les scores dans le rapport.

## Tester une récompense plus sévère

Les variantes `pertes_x15` et `pertes_x2` multiplient uniquement les récompenses négatives par 1,5 et 2 pendant l’apprentissage. La récompense positive reste inchangée. Les frais sont déjà inclus dans le rendement logarithmique : cette asymétrie ajoute donc une préférence contre les pertes nettes.

L’hypothèse est que cette préférence pourrait réduire les prises de position peu utiles. L’hypothèse opposée est que le modèle préfère rester en cash. Les colonnes d’exposition, de transactions et de rendement permettent de départager ces comportements.

La somme des récompenses n’a plus la même échelle ni la même signification entre variantes. Le classement utilise toujours **le capital final après frais**, avec des références cash et Buy and Hold identiques. Une récompense d’apprentissage plus élevée ne sera pas présentée comme un meilleur profit.

## Utilisation dans VS Code

Ouvrir `sac_2_campagne_24_configs.ipynb`, choisir `.venv` et exécuter les cellules dans l’ordre. Le dossier par défaut est `outputs/sac-large-20261210/`. Le catalogue et les durées sont visibles avant la cellule d’entraînement.

Chaque modèle possède ses fichiers et sa configuration. Le fichier `state.json` conserve les chemins nécessaires à la reprise. Le classement ignore les configurations qui n’ont pas encore leurs trois graines évaluées. Les rapports intermédiaires indiquent les résultats disponibles ; ils peuvent donc évoluer pendant la campagne.

WandB contient un groupe par configuration et par étape (`screen` ou `confirm`). Les noms incluent l’étape, la configuration, son identifiant et la graine. Les métriques de validation ajoutent les frais, les transactions, l’exposition et le drawdown au score net. Les CSV et `rapport.md` sont mis à jour dans le dossier de campagne.

`RUN_TEST = False` reste la valeur par défaut. Le test final est disponible après les deux confirmations et concerne uniquement la meilleure configuration confirmée, sur ses trois graines. Les dates restent figées.

## Résultats à analyser dans le rapport

Pour chaque réglage, garder la question, les paramètres réels, le budget réel, les graines, le rendement par actif et la moyenne. Ajouter l’écart-type entre graines, les frais, les transactions, l’exposition et le drawdown. Le drawdown global affiché est une moyenne des drawdowns maximaux des simulations par actif, pas celui d’un portefeuille combiné.

Le rapport automatique résume les scores effectivement calculés. Il faut ensuite expliquer quelles hypothèses sont soutenues ou écartées. Un essai moins bon reste utile s’il explique l’effet d’un réglage. Une moyenne positive avec une graine négative reste un résultat instable à présenter comme tel.

Les trois configurations initiales du notebook `sac_1_comparaison.ipynb` restent la première comparaison à budget convenu avec PPO. La nouvelle campagne est exploratoire et dépense davantage de calcul. Comparer les meilleurs agents obtenus demande de déclarer les budgets totaux réellement dépensés. Attribuer une différence au seul algorithme exige également le même environnement et la même récompense d’apprentissage ; les variantes de seuil et de pénalité doivent être signalées.

Multiplier les essais augmente le risque de retenir par hasard un bon score sur cette validation. Les trois graines mesurent la variation de l’apprentissage sur les mêmes marchés. Elles ne démontrent pas la robustesse à d’autres périodes. Le test reste court et a déjà été consulté lors du premier essai historique.

## État de la livraison

Le catalogue, l’exécution par étapes, la reprise et les métriques ont été vérifiés avec des budgets courts. Ces vérifications techniques ne constituent pas les résultats de la campagne à 50 000 et 200 000 transitions. La campagne complète reste à lancer depuis le nouveau notebook.

## Sources techniques

- [SAC — Stable-Baselines3 2.9.2](https://stable-baselines3.readthedocs.io/en/v2.9.2/modules/sac.html) : paramètres et coefficient d’entropie.
- [SAC — OpenAI Spinning Up](https://spinningup.openai.com/en/latest/algorithms/sac.html) : objectif combinant récompense et entropie.
- [Conseils d’expérimentation — Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html) : répétitions et évaluation.

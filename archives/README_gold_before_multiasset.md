# Reinforcement Learning - Trading sur l’or

Projet du module Reinforcement Learning de CPE Lyon, à partir du sujet et du notebook fournis par Rémy Chaput.

Nous construisons un agent qui choisit la proportion d’or et de monnaie dans un portefeuille simulé. L’objectif est de maximiser la valeur finale du portefeuille, en tenant compte des frais.

**État actuel :** données préparées, 11 features construites, environnement vérifié, connexion WandB fonctionnelle et deux stratégies de référence évaluées sur la validation. Le premier SAC, entraîné pendant 50 000 transitions, obtient 952,54 sur la validation (-4,75 %), derrière les deux références.

Dernière mise à jour : **9 décembre 2026**.

## 1. Fichiers du projet

| Fichier ou dossier | Rôle |
| --- | --- |
| `Projet.ipynb` | Notebook de travail : explications, préparation, environnement et expériences |
| `Example-projet.ipynb` | Notebook de départ de l’enseignant |
| `index.pdf` | Sujet et consignes du projet |
| `requirements.txt` | Dépendances Python avec leurs versions |
| `data/` | Neuf jeux de données historiques fournis par l’enseignant |
| `.gitignore` | Exclusions des environnements, identifiants, caches et résultats générés |
| `wandb/` | Fichiers locaux des runs, exclus de Git |

## 2. Installation et exécution dans VS Code

Utiliser **Python 3.12** pour se rapprocher de l’environnement de développement actuel.

Depuis le dossier du projet :

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Si la commande `python3` désigne déjà Python 3.12, elle peut remplacer `python3.12`.
Sous Windows, activer l’environnement avec `.venv\Scripts\activate`.

Dans VS Code :

1. Installer les extensions **Python** et **Jupyter** de Microsoft.
2. Ouvrir `Projet.ipynb` et sélectionner le noyau `.venv`.
3. Vérifier que le dossier de travail est la racine du projet et que les données sont présentes dans `data/`.
4. Se connecter à WandB avec son propre compte.
5. Exécuter les cellules dans l’ordre ; les cellules contenant `wandb.init()` créent de nouveaux runs lorsqu’elles sont relancées.

La récompense et la configuration sont définies avant `create_env`. La fonction est définie une seule fois, puis utilisée pour vérifier l’environnement et exécuter les références.

Les versions installées sur la machine de développement sont renseignées dans `requirements.txt`. Une installation sur les machines des autres membres reste à vérifier. Stable-Baselines3 2.9.2 et PyTorch 2.15.0 sont installés et ajoutés aux dépendances.

## 3. Configuration

| Paramètre | Valeur |
| --- | --- |
| Environnement fourni | `gym-trading-env-continuous` |
| Données | Fichiers `.pkl` fournis par l’enseignant |
| Pas des observations | Bougies horaires disponibles |
| `portfolio_initial_value` | `1000` |
| `trading_fees` | `0.1 / 100`, soit 0,1 % par transaction |
| `borrow_interest_rate` | `0.02 / 100 / 24`, soit 0,02 % par jour rapporté à une heure |

Nous commençons sur l’or. L’évaluation sur les autres actifs reste à faire.

## 4. Données de l’or et découpage

Fichier utilisé : `data/yfinance-GOLDUSD-1h.pkl`.

Vérifications enregistrées dans le notebook :

- 11 532 lignes et 6 colonnes avant les features.
- Période : du 21 novembre 2023 à 13 h au 21 novembre 2025 à 13 h, selon les dates du fichier, sans hypothèse supplémentaire sur leur fuseau horaire.
- Dates triées, aucune date dupliquée et aucune valeur manquante dans les colonnes affichées.
- 406 bougies ont un volume nul ; le volume n’est pas utilisé dans les features actuelles.
- 518 intervalles entre deux bougies successives ont un pas différent d’une heure. Ils peuvent notamment correspondre aux interruptions de cotation ; une fenêtre de 24 bougies ne représente pas nécessairement 24 heures calendaires.

Nous gardons l’ordre chronologique. Les proportions sont calculées sur le nombre de lignes, sans mélange aléatoire.

| Ensemble | Rôle | Lignes brutes | Lignes avec features | Période brute |
| --- | --- | ---: | ---: | --- |
| Entraînement | Apprendre les paramètres de l’agent | 8 072 | 7 905 | 21/11/2023 13:00 au 22/04/2025 02:00 |
| Validation | Comparer les configurations | 1 730 | 1 730 | 22/04/2025 03:00 au 06/08/2025 18:00 |
| Test | Évaluation finale après les choix | 1 730 | 1 730 | 06/08/2025 19:00 au 21/11/2025 13:00 |

Les 167 premières lignes sont retirées après calcul des indicateurs, car la moyenne mobile la plus longue nécessite 168 observations. Les frontières temporelles initiales sont conservées. Aucune performance de trading n’a encore été mesurée sur le test.

## 5. Les 11 features

| Feature | Calcul ou signification |
| --- | --- |
| `feature_return_1` | Rendement relatif sur une bougie |
| `feature_return_24` | Rendement relatif sur 24 bougies |
| `feature_volatility_24` | Écart-type des rendements sur 24 bougies |
| `feature_ma_gap_24` | Prix / moyenne mobile 24 - 1 |
| `feature_ma_gap_72` | Prix / moyenne mobile 72 - 1 |
| `feature_ma_gap_168` | Prix / moyenne mobile 168 - 1 |
| `feature_ma_cross_24_72` | Moyenne mobile 24 / moyenne mobile 72 - 1 |
| `feature_rsi_14` | RSI de Wilder sur 14 bougies, divisé par 100 |
| `feature_fib_direction_72` | Orientation approximative à partir de l’ordre des extrêmes sur 72 bougies |
| `feature_fib_ratio_72` | Ratio du niveau de retracement le plus proche du prix |
| `feature_fib_gap_72` | Distance signée au niveau retenu, divisée par le prix |

### Calcul de Fibonacci

Sur les 72 dernières bougies, nous calculons le plus haut H et le plus bas L. Le code retient la première occurrence de chaque extrême en cas d’égalité.

- Si le plus haut est plus récent que le plus bas : orientation `+1`, niveaux `H - ratio × (H - L)`.
- Sinon : orientation `-1`, niveaux `L + ratio × (H - L)`.
- Ratios testés : `0.236`, `0.382`, `0.5`, `0.618`, `0.786`.
- Le niveau le plus proche minimise la distance absolue au prix courant.

Il s’agit de repères automatiques sur une fenêtre glissante, pas d’une détection parfaite des mouvements du marché. Leur utilité reste à mesurer.

### Disponibilité de l’information

Les indicateurs utilisent uniquement la bougie courante et les précédentes, sans fenêtre centrée ni normalisation sur tout le fichier. L’environnement observé exécute l’action au prix de clôture courant puis avance à la bougie suivante : nous supposons une décision après clôture, avec exécution à ce prix dans la simulation.

Les features sont calculées sur la série ordonnée avant de reprendre les frontières des trois ensembles : les périodes suivantes peuvent ainsi utiliser l’historique passé. Cette construction n’utilise pas leurs données futures. Elle ne modélise toutefois pas le délai d’exécution ni le glissement de prix d’une transaction réelle.

## 6. Environnement de simulation

Nous utilisons `TradingEnv` pour fournir explicitement un ensemble de données à la fois et conserver les périodes séparées.

- Action continue entre `0` et `1` : proportion cible investie dans l’or.
- `0` : tout en monnaie ; `0.5` : moitié or, moitié monnaie ; `1` : tout en or.
- Position initiale : `0.0`, donc tout en monnaie.
- Aucun emprunt prévu dans cette première configuration.
- Observation : 11 features statiques + 2 informations dynamiques sur les positions, soit **13 valeurs**.

Dans le fork installé, `position_range` décrit l’espace d’actions mais ne constitue pas un blocage strict des actions manuelles hors limites. Les politiques devront respecter ces bornes.

## 7. Fonction de récompense

Nom : `log_portfolio_return`, fonction `log_portfolio_reward(history)`.

```text
r_t = ln(V_t / V_(t-1))
```

V est la valeur du portefeuille, frais inclus. Une hausse donne une récompense positive, une baisse une récompense négative et une valeur constante donne zéro. Nous ne soustrayons pas les frais une seconde fois.

Cette fonction reprend explicitement la récompense par défaut du simulateur. Sans actualisation, la somme des récompenses vaut `ln(V_final / V_initial)`. Cela préserve le classement par valeur finale pour des trajectoires avec un capital initial fixe. Une espérance de logarithme reste différente d’une espérance de valeur finale, et un facteur d’actualisation inférieur à 1 modifie aussi l’objectif d’apprentissage.

Le score de comparaison demeure donc la **valeur finale du portefeuille**. La fonction explicite refuse les valeurs de portefeuille non positives ; la gestion complète des fins d’épisode et de leurs récompenses devra être vérifiée avant d’autoriser l’emprunt ou des positions plus risquées.

## 8. Suivi partagé dans WandB

[Ouvrir le projet gold-trading-rl](https://forge.coreweave.com/wandb/2vzh54v4bm-cpe-lyon-formation-continue/gold-trading-rl)

```python
WANDB_ENTITY = "2vzh54v4bm-cpe-lyon-formation-continue"
WANDB_PROJECT = "gold-trading-rl"
```

Chaque membre utilise son propre compte et sa propre clé. La clé doit être saisie dans l’invite de connexion, jamais écrite dans le notebook ou dans un fichier versionné.

Runs déjà réalisés :

- `verification-connexion` : vérification d’accès, sans résultat de trading.
- `baseline-cash-validation` : référence tout en monnaie.
- `baseline-buy_and_hold-validation` : référence acheter et conserver.

Les références enregistrent la configuration de l’environnement, l’actif, la stratégie, la période, la valeur finale et le rendement. Pour SAC, nous ajouterons les hyperparamètres, les features, la récompense, les graines aléatoires et les métriques utiles. Le suivi du premier entraînement est en place : valeur du portefeuille, positions, récompenses par épisode et pertes des réseaux.

## 9. Résultats obtenus à ce stade

Résultats sauvegardés dans le notebook et confirmés dans WandB, sur la validation de l’or uniquement :

| Stratégie | Valeur initiale | Valeur finale | Rendement |
| --- | ---: | ---: | ---: |
| Tout en monnaie | 1 000 | 1 000,00 | 0,00 % |
| Buy and Hold | 1 000 | 981,03 | -1,90 % |
| SAC, graine 42 | 1 000 | 952,54 | -4,75 % |
| SAC + seuil 5 points, même modèle | 1 000 | 976,01 | -2,40 % |

Buy and Hold achète une fois au départ puis conserve la quantité achetée : il ne rééquilibre pas le portefeuille à chaque bougie. Le résultat inclut les frais d’achat ; aucune vente finale n’est forcée.

Rester en monnaie est la meilleure des deux références sur cette période. Un agent qui bat uniquement Buy and Hold n’a donc pas nécessairement gagné de l’argent. Le premier SAC fait moins bien que les deux références sur cette période.

## 10. Premier candidat RL : SAC

Nous retenons **Soft Actor-Critic** comme premier candidat parce qu’il accepte des actions continues et peut réutiliser les expériences grâce à son replay buffer.

- L’acteur apprend une politique stochastique.
- Deux critiques estiment les valeurs des actions pour limiter leur surestimation.
- L’algorithme combine retour attendu et entropie pour encourager l’exploration.
- SAC est Actor-Critic, model-free et off-policy.

La première configuration utilise 50 000 transitions, une graine de 42 et le CPU. Le taux d’apprentissage vaut 0,0003, gamma 0,99, le buffer contient au maximum 100 000 transitions et les mises à jour commencent après 1 000 transitions. Les mini-batches contiennent 256 transitions, les réseaux ont deux couches de 128 neurones, tau vaut 0,005 et le coefficient d’entropie est automatique, initialisé à 0,001.

Ce sont des réglages de départ à comparer sur la validation. Une comparaison avec un second algorithme, par exemple PPO, reste à faire. Le premier entraînement de 50 000 transitions est terminé.

Un test technique de 40 transitions sur un court extrait d’entraînement a vérifié les mises à jour, les métriques du callback et la sauvegarde/relecture du modèle, sans connexion à WandB. Il ne constitue pas un résultat de performance.

### Premier entraînement

Run : [sac-gold-seed-42](https://forge.coreweave.com/wandb/2vzh54v4bm-cpe-lyon-formation-continue/gold-trading-rl/runs/5izcnhmi).

Le modèle est sauvegardé dans `models/5izcnhmi/sac_gold.zip`, après 50 000 transitions sur l’entraînement uniquement. Le modèle sauvegardé indique bien la graine 42 et les 50 000 transitions.

La dernière valeur d’entraînement est de 973,26, à la transition 2 576 du septième épisode. Ce n’est ni la valeur de fin d’un épisode complet ni un score de validation. La perte du critic vaut environ 0,00000127 ; le zéro affiché dans le résumé court est un arrondi.

Évaluation : [sac-gold-validation-seed-42](https://forge.coreweave.com/wandb/2vzh54v4bm-cpe-lyon-formation-continue/gold-trading-rl/runs/e5ykhdsn). Le modèle figé termine à 952,54, soit -4,75 %, sur les 1 730 bougies de validation.

Un rejeu local du modèle, sans apprentissage ni nouveau run, retrouve ce score. Le portefeuille est rééquilibré à chacune des 1 729 transitions. La diminution de valeur au prix d’exécution lors des transactions totalise 32,63 de frais. Les variations de prix sur les positions effectivement détenues contribuent à -14,83 : la perte totale vaut donc 47,46. Cette décomposition n’est pas le résultat d’une stratégie alternative sans frais.

L’exposition moyenne à l’or est de 58,30 % et la baisse maximale depuis un sommet de la valeur du portefeuille est de 7,31 %. Ces mesures portent sur une seule configuration et une seule période de validation ; le test reste inutilisé.

Avec un seuil de rééquilibrage de 5 points, le même modèle termine à 976,01 sur l’or, soit -2,40 %. Cela améliore le premier score de 23,47, mais reste en dessous de cash et Buy and Hold. Le seuil reste un réglage choisi sur la validation.

## 11. Avancement et prochaines étapes

- [x] Dépôt GitHub partagé et environnement Python préparé.
- [x] Chargement et vérifications initiales des données de l’or.
- [x] Découpage chronologique et construction de 11 features.
- [x] Création de l’environnement et vérification des 13 observations.
- [x] Connexion au projet WandB partagé.
- [x] Mesure des références cash et Buy and Hold sur la validation.
- [x] Choix initial de SAC et définition explicite de la récompense.
- [x] Installer Stable-Baselines3 2.9.2 et vérifier l’environnement avec `check_env`.
- [x] Définir les hyperparamètres initiaux : 50 000 transitions, graine 42.
- [x] Entraîner un premier SAC pendant 50 000 transitions et suivre l’apprentissage dans WandB.
- [x] Comparer le premier SAC aux deux références sur la validation.
- [ ] Comparer les configurations et l’apport des groupes de features.
- [ ] Répéter les expériences avec plusieurs graines.
- [ ] Évaluer la configuration retenue sur le test, une fois les choix terminés.
- [x] Évaluer le modèle Gold sur les neuf actifs, sur une fenêtre commune de validation.
- [ ] Finaliser le protocole d’évaluation multi-actifs pour le rendu.
- [ ] Finaliser le rapport WandB public et l’archive de rendu.

## 12. Sources

Sources de référence :

- `index.pdf` et `Example-projet.ipynb`, fournis par l’enseignant.
- Code du fork `gym-trading-env-continuous` installé, pour le calendrier des décisions et la récompense par défaut.
- [Documentation Gym Trading Env](https://gym-trading-env.readthedocs.io/en/latest/) : à compléter par les particularités du fork fourni.
- [SAC - Spinning Up](https://spinningup.openai.com/en/latest/algorithms/sac.html).
- [RSI et lissage de Wilder - Fidelity](https://www.fidelity.com/bin-public/060_www_fidelity_com/documents/learning-center/trading-with-momentum-transcript.pdf).
- [Retracements de Fibonacci - Charles Schwab](https://www.schwab.com/learn/story/using-fibonacci-retracement-levels-on-thinkorswim).

## Vérifications du notebook

Les cellules de code ont été rejouées dans l’ordre en local, sans connexion ni envoi de nouveaux runs à WandB. Les appels WandB ont été remplacés uniquement pour cette vérification.

- Les trois périodes sont séparées et contiennent 7 905, 1 730 et 1 730 observations après création des features.
- Les 11 features sont finies et le RSI est compris entre 0 et 1.
- Les features sur des historiques de 1 000 et 8 072 lignes sont identiques aux mêmes lignes du calcul complet : aucun changement lié à l’ajout de données futures dans ces contrôles.
- Les références donnent de nouveau 1 000 pour cash et 981,034182 pour Buy and Hold. Le second résultat correspond aussi au calcul indépendant à partir des prix et des frais.
- `create_env` utilise bien la récompense explicite et accepte une action NumPy de forme `(1,)`, attendue pour SAC.

Le notebook a ensuite été réorganisé : récompense, configuration, une seule fonction `create_env`, vérification de l’environnement puis références. Toutes les cellules de code ont été exécutées dans cet ordre avec le noyau `.venv` et les références ont été renvoyées dans WandB. Les sorties sont enregistrées dans le notebook.

L’environnement passe les contrôles de Stable-Baselines3 2.9.2. Le conseil sur les actions dans `[-1, 1]` est un avertissement : SAC convertit les actions vers notre intervalle `[0, 1]`. Le premier entraînement SAC est terminé.

## Transfert du modèle Gold sur les neuf actifs

Modèle `5izcnhmi`, inchangé, avec un seuil de rééquilibrage de 5 points. Fenêtre de validation commune : du 22 avril 2025 à 03:00 au 6 août 2025 à 18:00. Chaque simulation repart de 1 000 avec les mêmes frais. Les horaires de cotation expliquent les différences de nombre de bougies.

| Actif | Buy and Hold | SAC + seuil 5 points | Rendement SAC | Rééquilibrages |
| --- | ---: | ---: | ---: | ---: |
| BTCUSD | 1307.70 | 1117.36 | +11.74 % | 354 |
| DOGEEUR | 1263.38 | 1006.70 | +0.67 % | 511 |
| ETHUSD | 2326.38 | 1315.40 | +31.54 % | 519 |
| AAPL | 1082.69 | 1055.29 | +5.53 % | 105 |
| CAC40 | 1055.70 | 1010.03 | +1.00 % | 89 |
| EURUSD | 1009.95 | 992.40 | -0.76 % | 180 |
| GOLDUSD | 981.03 | 976.01 | -2.40 % | 215 |
| S&P500 | 1209.00 | 1095.05 | +9.51 % | 49 |
| STOXX50 | 1073.33 | 1022.10 | +2.21 % | 83 |

Valeurs finales moyennes en base 1 000 : cash **1000.00**, Buy and Hold **1256.57**, SAC avec seuil **1065.59**. SAC dépasse cash sur **7/9** actifs et Buy and Hold sur **0/9**.

Cette moyenne n’est pas un portefeuille combiné ni une conversion entre monnaies. Il s’agit du transfert d’un seul modèle entraîné sur l’or, sur une seule période de validation ; les modèles n’ont pas été entraînés séparément par actif et le test final reste inutilisé.

Résultats détaillés : `outputs/gold_transfer_validation.csv`. Graphique : `outputs/gold_transfer_validation.png`. Les runs WandB sont regroupés sous `gold-model-transfer-validation` ; un run de synthèse contient aussi le tableau et les moyennes.

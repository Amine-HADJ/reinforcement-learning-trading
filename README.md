# Reinforcement Learning - Trading sur l’or

Projet du module Reinforcement Learning de CPE Lyon, à partir du sujet et du notebook fournis par Rémy Chaput.

Nous construisons un agent qui choisit la proportion d’or et de monnaie dans un portefeuille simulé. L’objectif est de maximiser la valeur finale du portefeuille, en tenant compte des frais.

**État actuel :** données préparées, 11 features construites, environnement vérifié, connexion WandB fonctionnelle et deux stratégies de référence évaluées sur la validation. SAC est choisi comme premier candidat, mais aucun entraînement RL n’a encore été réalisé.

Dernière mise à jour : **4 décembre 2026**.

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

La fonction `create_env` est actuellement définie une première fois pour la prise en main, puis redéfinie après la définition explicite de la récompense. Pour les prochaines expériences, exécuter cette dernière définition et créer un nouvel environnement.

Les versions installées sur la machine de développement sont renseignées dans `requirements.txt`. Une installation sur les machines des autres membres reste à vérifier. La bibliothèque d’entraînement de SAC n’est pas encore ajoutée.

## 3. Contraintes imposées par le sujet

| Paramètre | Valeur |
| --- | --- |
| Environnement fourni | `gym-trading-env-continuous` |
| Données | Fichiers `.pkl` fournis par l’enseignant |
| Pas des observations | Bougies horaires disponibles |
| `portfolio_initial_value` | `1000` |
| `trading_fees` | `0.1 / 100`, soit 0,1 % par transaction |
| `borrow_interest_rate` | `0.02 / 100 / 24`, soit 0,02 % par jour rapporté à une heure |

Le développement commence sur l’or. Le notebook de l’enseignant demande également de calculer la **moyenne des valeurs finales sur l’ensemble des jeux de données** : cette évaluation multi-données reste à préparer pour le rendu.

Les features, la récompense, les actions autorisées, les algorithmes et leurs hyperparamètres peuvent être adaptés conformément au sujet.

## 4. Données de l’or et découpage

Fichier utilisé : `data/yfinance-GOLDUSD-1h.pkl`.

Vérifications enregistrées dans le notebook :

- 11 532 lignes et 6 colonnes avant les features.
- Période : du 21 novembre 2023 à 13 h au 21 novembre 2025 à 13 h, selon les dates du fichier, sans hypothèse supplémentaire sur leur fuseau horaire.
- Dates triées, aucune date dupliquée et aucune valeur manquante dans les colonnes affichées.
- Présence de volumes nuls ; le volume n’est pas utilisé dans les features actuelles.
- La continuité de toutes les heures n’a pas été vérifiée. Une fenêtre de 24 bougies ne représente pas nécessairement 24 heures calendaires.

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

Les références enregistrent la configuration de l’environnement, l’actif, la stratégie, la période, la valeur finale et le rendement. Pour SAC, nous ajouterons les hyperparamètres, les features, la récompense, les graines aléatoires et les métriques utiles. Ce suivi d’entraînement reste à implémenter.

## 9. Résultats obtenus à ce stade

Résultats sauvegardés dans le notebook et confirmés dans WandB, sur la validation de l’or uniquement :

| Stratégie | Valeur initiale | Valeur finale | Rendement |
| --- | ---: | ---: | ---: |
| Tout en monnaie | 1 000 | 1 000,00 | 0,00 % |
| Buy and Hold | 1 000 | 981,03 | -1,90 % |

Buy and Hold achète une fois au départ puis conserve la quantité achetée : il ne rééquilibre pas le portefeuille à chaque bougie. Le résultat inclut les frais d’achat ; aucune vente finale n’est forcée.

Rester en monnaie est la meilleure des deux références sur cette période. Un agent qui bat uniquement Buy and Hold n’a donc pas nécessairement gagné de l’argent. Aucun résultat de SAC n’est encore disponible.

## 10. Premier candidat RL : SAC

Nous retenons **Soft Actor-Critic** comme premier candidat parce qu’il accepte des actions continues et peut réutiliser les expériences grâce à son replay buffer.

- L’acteur apprend une politique stochastique.
- Deux critiques estiment les valeurs des actions pour limiter leur surestimation.
- L’algorithme combine retour attendu et entropie pour encourager l’exploration.
- SAC est Actor-Critic, model-free et off-policy.

C’est un candidat adapté à l’espace d’actions, pas une preuve de performance sur l’or. Les hyperparamètres, la durée d’entraînement et les modalités d’évaluation répétée restent à fixer. Une comparaison avec un second algorithme, par exemple PPO, est envisagée mais pas encore réalisée.

## 11. Avancement et prochaines étapes

- [x] Dépôt GitHub partagé et environnement Python préparé.
- [x] Chargement et vérifications initiales des données de l’or.
- [x] Découpage chronologique et construction de 11 features.
- [x] Création de l’environnement et vérification des 13 observations.
- [x] Connexion au projet WandB partagé.
- [x] Mesure des références cash et Buy and Hold sur la validation.
- [x] Choix initial de SAC et définition explicite de la récompense.
- [ ] Installer la bibliothèque d’apprentissage et vérifier sa compatibilité.
- [ ] Définir les hyperparamètres initiaux, le budget d’entraînement et les graines.
- [ ] Entraîner un premier SAC et suivre l’apprentissage dans WandB.
- [ ] Comparer SAC aux deux références sur la validation.
- [ ] Comparer les configurations et l’apport des groupes de features.
- [ ] Répéter les expériences avec plusieurs graines.
- [ ] Évaluer la configuration retenue sur le test, une fois les choix terminés.
- [ ] Préparer l’évaluation sur tous les jeux de données et leur score moyen.
- [ ] Finaliser le rapport WandB public et l’archive de rendu.

Le README sera mis à jour avec les nouvelles étapes, les choix et les résultats effectivement obtenus. Un résultat n’est présenté comme mesuré qu’après exécution et vérification.

## 12. Collaboration et rendu

Chaque membre travaille de préférence sur une branche dédiée, en évitant les modifications simultanées du même notebook. Relire les changements avant leur intégration et retirer les clés, données sensibles et fichiers temporaires des ajouts Git.

**Point à traiter :** les neuf fichiers `.pkl` sont actuellement suivis par Git et le `.gitignore` actuel ne les exclut pas. Ce README ne modifie ni cet état ni l’historique. Pour le rendu, les données doivent être exclues du ZIP ; une exclusion future dans `.gitignore` ne retirerait pas automatiquement les fichiers déjà suivis.

Le sujet demande un travail par groupe de 3 ou 4 et un ZIP contenant le code source ainsi qu’un fichier Markdown ou texte avec le meilleur score et le lien du rapport WandB public. Le rapport doit comparer les expériences et expliquer les choix. Ne pas inclure les données, `.git`, les fichiers `.wandb` ou les environnements virtuels dans le ZIP.

Le dépôt de travail est privé. Le rapport final devra être public conformément au sujet. Les sources externes utilisées doivent être citées.

## 13. Limites et sources

Projet pédagogique sur données historiques : les résultats ne valident pas une stratégie de trading réelle. Les performances passées ne garantissent pas le futur ; surapprentissage, changement de régime et absence de réaction du marché à l’agent limitent les conclusions.

Sources de référence :

- `index.pdf` et `Example-projet.ipynb`, fournis par l’enseignant.
- Code du fork `gym-trading-env-continuous` installé, pour le calendrier des décisions et la récompense par défaut.
- [Documentation Gym Trading Env](https://gym-trading-env.readthedocs.io/en/latest/) : à compléter par les particularités du fork fourni.
- [SAC - Spinning Up](https://spinningup.openai.com/en/latest/algorithms/sac.html).
- [RSI et lissage de Wilder - Fidelity](https://www.fidelity.com/bin-public/060_www_fidelity_com/documents/learning-center/trading-with-momentum-transcript.pdf).
- [Retracements de Fibonacci - Charles Schwab](https://www.schwab.com/learn/story/using-fibonacci-retracement-levels-on-thinkorswim).

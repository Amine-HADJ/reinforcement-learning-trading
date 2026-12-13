# Expériences PPO — résultats et comparaison avec SAC

Ce document résume les trois expériences PPO, leurs comparaisons avec SAC et le test final. Les montants sont des capitaux finaux en base 1 000, frais compris. Sauf mention contraire, les scores sont calculés sur la **validation** (22/04/2025 → 06/08/2025) : moyenne des neuf actifs pour chaque graine, puis moyenne des graines 0, 1 et 2.

Protocole commun à toutes les expériences, repris de `trading_common.py` : mêmes données et features, normalisation ajustée sur l’entraînement, épisodes de 512 bougies sur `MultiDatasetTradingEnv`, récompense 100 × rendement logarithmique, frais de 0,1 %, positions dans [0, 1], un poids égal par actif.

## Vue d’ensemble

| Expérience | Notebook | Seuil | Budget par entraînement | Meilleure configuration | Validation | Référence SAC (mêmes règles) |
|---|---|---:|---:|---|---:|---:|
| 1. Premier PPO | `ppo_1_base.ipynb` | 0,05 | 100 000 | `lr1e-4` | 1 024,38 | 967,18 (`lr3e-4`, `sac_1_comparaison.ipynb`) |
| 2. PPO-sym, étape 1 | `ppo_2_symetrique.ipynb` | 0,05 | 100 000 | `lr1e-4` | **1 060,14** | 967,18 (`lr3e-4`, `sac_1_comparaison.ipynb`) |
| 3. PPO-sym, étape 2 | `ppo_3_symetrique_seuil30_final.ipynb` | 0,30 | 200 000 | `ent0.01` | **1 126,18** | 1 039,95 (`croise_seuil30_auto`, `sac_2_campagne_24_configs.ipynb`) |

Buy and Hold atteint 1 256,17 (+25,62 %) sur la validation, cash 1 000. Aucun agent ne bat Buy and Hold en moyenne.

**Test final** (06/08/2025 → 29/08/2025, expérience 3, `ent0.01`) : **999,63 (−0,04 %)**, contre 1 034,50 pour Buy and Hold.

## Configurations PPO

Les trois configurations sont identiques dans les trois expériences, pour isoler l’effet de chaque changement de protocole. Base : valeurs par défaut de Stable-Baselines3 2.9.2, avec les réglages communs alignés sur le meilleur SAC officiel.

| Paramètre | Valeur |
|---|---|
| `learning_rate` | 3e-4 |
| `n_steps` | 2 048 (4 épisodes de 512 bougies par mise à jour) |
| `batch_size`, `n_epochs` | 64, 10 |
| `gamma`, `gae_lambda` | 0,99, 0,95 |
| `clip_range`, `vf_coef`, `max_grad_norm` | 0,2, 0,5, 0,5 |
| `ent_coef` | 0,0 |
| `net_arch` | [256, 256] (politique et critique) |

| Configuration | Modification | Question |
|---|---|---|
| `baseline` | aucune | PPO avec les réglages communs du meilleur SAC. |
| `lr1e-4` | `learning_rate=1e-4` | Même variation que celle testée pour SAC. |
| `ent0.01` | `ent_coef=0.01` | Une prime d’exploration évite-t-elle que la politique se fige ? |

PPO termine son dernier rollout : 100 352 transitions réelles pour un budget de 100 000, 200 704 pour 200 000.

## Expérience 1 — premier PPO : bloqué en cash

| Configuration | Capital moyen | Écart-type entre graines | Graines 0 / 1 / 2 |
|---|---:|---:|---|
| `lr1e-4` | 1 024,38 | 2,72 points | 1 002,83 / 1 015,32 / 1 055,01 |
| `ent0.01` | 1 020,00 | 0,86 point | 1 012,47 / 1 018,10 / 1 029,42 |
| `baseline` | 1 011,10 | 3,05 points | 980,99 / 1 010,27 / 1 042,02 |

PPO bat SAC (967,18), mais surtout parce qu’il **ne trade presque pas** : rester en cash (1 000) fait déjà mieux que SAC.

- Exposition moyenne de 1,7 à 3,3 % selon la configuration.
- 95 à 98 % des actions proposées sont ≤ 0, donc ramenées à « tout en cash ».
- Pour `lr1e-4`, aucune position sur 6 actifs sur 9 (BTC, CAC40, EURUSD, or, S&P500, STOXX50), pour les trois graines. Les gains viennent de quelques positions sur DOGE et ETH.

**Cause.** La politique de PPO tire ses actions dans une loi normale centrée au départ sur 0, c’est-à-dire sur le bord « tout en cash » de l’intervalle [0, 1]. Les tirages négatifs sont coupés à 0. Quand la moyenne passe sous 0, presque toutes les actions donnent du cash, et une petite modification de la politique ne change plus le comportement : l’agent n’apprend plus à en sortir. SAC n’a pas ce problème, car il comprime ses actions avec `tanh`.

## Expérience 2 — actions symétriques (PPO-sym)

**Changement unique** (`ppo_actions.py`) : PPO produit une action dans [−1, 1], convertie en position par `position = (action + 1) / 2`. Au départ, les positions sont centrées sur 0,5 (16 % des tirages à 0 au lieu de 50 %). `SymmetricPPO.predict` applique la même conversion pendant l’évaluation commune. Ce réglage est interne à PPO et ne modifie pas les règles de trading.

| Configuration | Capital moyen | Écart-type entre graines | Graines 0 / 1 / 2 |
|---|---:|---:|---|
| **`lr1e-4`** | **1 060,14** | 4,57 points | 1 009,50 / 1 072,71 / 1 098,20 |
| `baseline` | 1 050,64 | 2,48 points | 1 076,41 / 1 027,01 / 1 048,52 |
| `ent0.01` | 1 047,87 | 2,92 points | 1 065,37 / 1 014,12 / 1 064,11 |

Les neuf modèles terminent au-dessus de 1 000.

| Comportement (moyenne des actifs et des graines) | Exposition | Transactions | Frais | Drawdown max |
|---|---:|---:|---:|---:|
| Premier PPO, `lr1e-4` | 2,2 % | 26 | 7,7 | 2,2 % |
| PPO-sym, `lr1e-4` | 75,9 % | 166 | 37,5 | 12,7 % |

### Comparaison par actif avec SAC officiel (rendement en %, validation)

| Actif | SAC `lr3e-4` (g0 / g1 / g2 → moyenne) | Premier PPO `lr1e-4` | PPO-sym `lr1e-4` (g0 / g1 / g2 → moyenne) | Buy and Hold |
|---|---|---:|---|---:|
| BTC | −7,0 / −12,5 / −6,5 → **−8,6** | 0,0 | 1,2 / 16,3 / 14,0 → **+10,5** | +30,8 |
| ETH | 16,3 / 9,0 / 6,5 → **+10,6** | +15,8 | 27,1 / 38,7 / 61,8 → **+42,6** | +132,6 |
| DOGE | 0,4 / −29,8 / −27,6 → **−19,0** | +5,7 | −26,6 / −16,1 / −17,4 → **−20,0** | +26,3 |
| AAPL | −2,9 / 2,3 / −1,0 → **−0,6** | +0,4 | −7,0 / 0,3 / 4,9 → **−0,6** | +7,9 |
| S&P500 | 4,0 / 4,4 / 3,9 → **+4,1** | 0,0 | 15,1 / 17,9 / 17,5 → **+16,8** | +20,9 |
| CAC40 | −4,1 / −0,4 / −1,5 → **−2,0** | 0,0 | 2,9 / 3,7 / 6,4 → **+4,3** | +5,6 |
| STOXX50 | −2,0 / −1,5 / −2,6 → **−2,0** | 0,0 | 1,2 / 5,7 / 7,7 → **+4,9** | +7,3 |
| EURUSD | −4,5 / −6,3 / −2,2 → **−4,4** | 0,0 | −0,3 / 1,0 / −0,7 → **0,0** | +1,0 |
| Or | −10,2 / −7,6 / −5,3 → **−7,7** | 0,0 | −5,1 / −2,1 / −5,8 → **−4,3** | −1,9 |
| **Moyenne** | **−3,3** | **+2,4** | **+6,0** | **+25,6** |

Épisodes gagnants (sur 27) : SAC 8, premier PPO 6, PPO-sym 18. Épisodes au-dessus de Buy and Hold : SAC 0, premier PPO 3 (or, en restant en cash pendant la baisse), PPO-sym 2.

**Lecture.** PPO-sym est le meilleur des trois sur six actifs et stable entre graines sur les actions et indices (S&P500 de +15 à +18 %). DOGE reste un échec pour SAC comme pour PPO-sym : 571 transactions et 112 de frais en moyenne pour PPO-sym. Avec 76 % d’exposition dans un marché en hausse, un agent passif investi à 76 % ferait environ +19 % : les décisions d’entrée et de sortie de PPO-sym coûtent encore plus qu’elles ne rapportent.

## Expérience 3 — PPO-sym, seuil de 30 points et 200 000 transitions

Mêmes règles que le meilleur SAC exploratoire `croise_seuil30_auto` (seuil 0,30 à l’entraînement et à l’évaluation, 200 000 transitions réentraînées depuis zéro, graines 0 à 2, récompense sans pénalité ajoutée). Le seuil ignore tout ordre qui modifie la position de moins de 30 points.

| Algorithme | Configuration | Capital moyen | Écart-type entre graines | Graines 0 / 1 / 2 |
|---|---|---:|---:|---|
| **PPO-sym** | **`ent0.01`** | **1 126,18 (+12,6 %)** | 7,94 points | 1 201,29 / 1 043,10 / 1 134,13 |
| PPO-sym | `lr1e-4` | 1 113,37 (+11,3 %) | 9,51 points | 1 036,56 / 1 083,75 / 1 219,81 |
| PPO-sym | `baseline` | 1 099,55 (+10,0 %) | 6,55 points | 1 138,92 / 1 023,94 / 1 135,79 |
| SAC | `croise_seuil30_auto` | 1 039,95 (+4,0 %) | 2,57 points | 1 068,73 / 1 031,83 / 1 019,28 |

Les trois configurations PPO font mieux que SAC.

| Comportement PPO-sym | Capital | Frais par actif | Transactions | Exposition | Drawdown max |
|---|---:|---:|---:|---:|---:|
| Étape 1 (seuil 0,05), `lr1e-4` | 1 060,14 | 37,5 | 166 | 75,9 % | 12,7 % |
| Étape 2 (seuil 0,30), `ent0.01` | 1 126,18 | 26,2 | 49 | 61,3 % | 10,9 % |

### Comparaison par actif (rendement en %, validation)

| Actif | PPO-sym `ent0.01` (g0 / g1 / g2 → moyenne) | SAC `croise_seuil30_auto` (g0 / g1 / g2 → moyenne) | Buy and Hold |
|---|---|---|---:|
| BTC | 30,6 / 22,5 / 6,4 → **+19,8** | 2,3 / 8,0 / 8,3 → **+6,2** | +30,8 |
| ETH | 79,8 / 34,0 / 73,3 → **+62,4** | 38,5 / 20,6 / 14,0 → **+24,4** | +132,6 |
| DOGE | 35,2 / −28,5 / 17,4 → **+8,0** | 4,9 / −12,1 / −12,3 → **−6,5** | +26,3 |
| AAPL | 5,1 / 3,7 / 6,7 → **+5,2** | 9,5 / 6,0 / −0,6 → **+5,0** | +7,9 |
| S&P500 | 20,7 / 5,6 / 13,8 → **+13,4** | 8,5 / 8,2 / 6,0 → **+7,5** | +20,9 |
| CAC40 | 5,0 / 1,6 / 4,1 → **+3,6** | 1,5 / 1,2 / 0,7 → **+1,2** | +5,6 |
| STOXX50 | 6,8 / 3,1 / 4,0 → **+4,6** | −0,6 / −1,1 / 2,8 → **+0,4** | +7,3 |
| EURUSD | 0,0 / −0,1 / −1,9 → **−0,7** | 0,7 / 0,5 / 0,2 → **+0,5** | +1,0 |
| Or | −1,8 / −3,0 / −3,1 → **−2,6** | −3,6 / −2,6 / −1,9 → **−2,7** | −1,9 |
| **Moyenne** | **+12,6** | **+4,0** | **+25,6** |

Épisodes gagnants (sur 27) : PPO-sym 20, SAC 19. Épisodes au-dessus de Buy and Hold : 2 chacun.

**Lecture.** Le seuil réduit les transactions de 166 à 49 en moyenne ; DOGE passe de −20 % à +8 % (137 transactions au lieu de 571). PPO-sym est meilleur que SAC en moyenne, mais **trois fois moins régulier** entre graines (7,9 points contre 2,6) : sur DOGE, −28,5 % pour la graine 1 et +35,2 % pour la graine 0. Hypothèses : PPO n’utilise chaque lot de 2 048 transitions qu’une fois (98 mises à jour en 200 000 transitions), alors que SAC réutilise un buffer de 100 000 transitions ; le seuil élevé prolonge chaque position et amplifie l’effet d’une bonne ou d’une mauvaise entrée. Avec 61 % d’exposition, un agent passif ferait environ +15 % : les décisions de PPO n’ajoutent pas encore de valeur à la simple exposition au marché.

## Test final — PPO-sym, seuil 0,30, `ent0.01`

Évaluation unique sur le test (06/08/2025 → 29/08/2025, 113 à 547 bougies selon l’actif), sans réentraînement, avec les trois modèles retenus sur la validation. Section 6 de `ppo_3_symetrique_seuil30_final.ipynb`, runs WandB `ppo-sym-ent0.01-e2e40403-test-seed-0/1/2`.

| | Graine 0 | Graine 1 | Graine 2 | Moyenne |
|---|---:|---:|---:|---:|
| **PPO-sym `ent0.01`** | 988,89 | 988,77 | 1 021,22 | **999,63 (−0,04 %)** |
| Buy and Hold | | | | 1 034,50 (+3,45 %) |
| Cash | | | | 1 000,00 |

| Actif | Buy and Hold | PPO-sym (moyenne des graines) | Écart-type | Transactions | Exposition |
|---|---:|---:|---:|---:|---:|
| ETH | 1 172,03 | 1 119,53 | 158,78 | 20,0 | 67 % |
| AAPL | 1 089,13 | 1 019,53 | 13,86 | 3,7 | 66 % |
| Or | 1 015,09 | 1 007,46 | 15,52 | 6,3 | 44 % |
| S&P500 | 1 023,80 | 1 003,31 | 11,80 | 4,7 | 29 % |
| CAC40 | 1 008,46 | 995,60 | 14,88 | 2,3 | 39 % |
| STOXX50 | 1 014,96 | 993,65 | 11,22 | 2,3 | 36 % |
| EURUSD | 1 000,17 | 992,92 | 12,26 | 6,7 | 17 % |
| BTC | 945,61 | **965,50** | 23,72 | 11,3 | 66 % |
| DOGE | 1 041,20 | 899,14 | 50,25 | 34,3 | 58 % |

11 épisodes gagnants sur 27, 5 au-dessus de Buy and Hold. Le seul actif où PPO bat Buy and Hold en moyenne est BTC, en baisse sur la période.

**Lecture.** Le gain de validation (+12,6 %) ne se retrouve pas sur le test. L’écart peut venir du changement de marché (hausse beaucoup plus faible) et d’un score de validation optimiste après des choix faits sur cette même période. Le test ne dure qu’environ trois semaines et la variance entre graines est forte : il ne suffit pas à conclure à l’absence ou à la présence d’une stratégie utile.

## Budget de calcul et équité des comparaisons

| Algorithme | Entraînements | Transitions | Configurations testées |
|---|---:|---:|---|
| SAC (expériences identifiées) | 87 | 5,7 M | 3 officielles + 24 exploratoires |
| SAC (avec les essais hors campagne visibles dans WandB) | 105 | ≈ 6,8 M | — |
| PPO | 27 | ≈ 3,6 M | 3, dans 3 versions (premier PPO, PPO-sym, PPO-sym seuil 0,30) |

- **Étape 1** (PPO-sym contre SAC officiel) : mêmes règles, même budget par entraînement, même nombre de configurations. Comparaison équitable.
- **Étape 2** (PPO-sym seuil 0,30 contre `croise_seuil30_auto`) : mêmes règles et même budget par entraînement. SAC a été choisi parmi 24 configurations triées sur la même validation, PPO parmi 3 configurations fixées d’avance. Cet écart avantage SAC ; le résultat de PPO n’en est que plus net.
- Les modèles SAC ont été entraînés sur macOS et les modèles PPO sous Linux (WSL) : à graine égale, les calculs ne sont pas identiques au bit près.
- Le stop suiveur de `sac_3_stop_suiveur_final.ipynb` modifie les règles de trading : ses scores ne sont pas comparables aux expériences PPO, qui n’ont pas de stop suiveur.

## Traçabilité

| Expérience | Dossier local (`outputs/`, non versionné) | Groupes WandB |
|---|---|---|
| 1. Premier PPO | `outputs/ppo-search-ab83f467/` | `ppo-search-ab83f467-…` |
| 2. PPO-sym | `outputs/ppo-sym-search-095970fd/` | `ppo-sym-search-095970fd-…` |
| 3. PPO-sym seuil 0,30 | `outputs/ppo-sym-s30-search-179698da/` | `ppo-sym-s30-search-179698da-…` |

Les modèles (`models/<id du run>/`) restent sur l’ordinateur de Mehdi. Les mesures de comportement (exposition, transactions, frais, drawdown) en validation proviennent de rejeux des modèles sauvegardés avec `evaluate_strategy(..., return_metrics=True)`, sans réentraînement ni run WandB. Celles du test sont produites par la cellule de test (`include_metrics=True`).

Outils : `ppo_actions.py` (actions symétriques) et `render_episodes.py`, qui rejoue un modèle sur la validation pour le renderer de `gym-trading-env` avec le seuil enregistré à son entraînement.

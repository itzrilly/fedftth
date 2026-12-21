# FedFTTH — banc expérimental

Code support du mémoire *Détection précoce d'anomalies dans les réseaux FTTH
par apprentissage automatique fédéré*.

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy pandas scikit-learn tensorflow matplotlib
```

Les données NAB sont téléchargées automatiquement au premier lancement depuis
le dépôt `numenta/NAB`.

## Organisation

| Fichier | Rôle | Section du mémoire |
|---|---|---|
| `config.py` | Tous les hyperparamètres | III.3.5 |
| `data.py` | Chargement NAB, fenêtrage, partitionnement fédéré | III.1, III.2, III.3.2 |
| `models.py` | Les quatre détecteurs | II.3, I.3.2 |
| `metrics.py` | Métriques de détection, délai, coûts | III.4 |
| `federated.py` | FedAvg, FedProx, simulation des déconnexions | II.4, III.3.3 |
| `run_experiments.py` | Production des tableaux du chapitre IV | IV |

## Utilisation

```bash
# vérification rapide (quelques minutes)
python run_experiments.py --exp data --quick
python run_experiments.py --exp communication --quick
python run_experiments.py --exp threshold --quick

# expérimentations complètes (plusieurs heures)
python run_experiments.py --exp h2
python run_experiments.py --exp h3
python run_experiments.py --exp h4
```

Les résultats sont écrits dans `results/*.csv`.

**L'option `--quick` produit des résultats non publiables** : 5 rounds, 1 époque
locale, 5 clients, 1 graine. Elle sert uniquement à vérifier que la chaîne
s'exécute. Les résultats destinés au mémoire doivent être produits sans cette
option.

---

## Résultats de vérification obtenus

Ces chiffres proviennent d'exécutions réelles du code, en mode `--quick`. Ils
valident le fonctionnement de la chaîne, **pas la performance du système**.

### Partitionnement (5 clients)

| Partition | n_train par client | Taux d'anomalie en test |
|---|---|---|
| IID | 8275 – 8276 (uniforme) | 0,198 – 0,214 |
| non-IID | 3428 – 15944 (hétérogène) | 0,186 – 0,243 |

Le partitionnement non-IID produit bien l'hétérogénéité recherchée, tant en
volume qu'en distribution. C'est un tableau directement exploitable au chapitre IV.

### Coût de communication (50 rounds, 10 clients)

| Modèle | Paramètres | Ko / round / nœud | Total |
|---|---|---|---|
| Autoencodeur dense | 1 352 | 10,56 | 0,26 Mo |
| LSTM Autoencoder | 9 897 | 77,32 | 1,89 Mo |
| Remontée centralisée | — | — | 1,01 Mo |

**À noter :** sur ce corpus, le LSTM fédéré échange davantage que ce que
coûterait la remontée centralisée. L'argument d'efficience de communication
avancé en II.4.3 ne tient donc que pour le modèle dense, et seulement au-delà
d'un certain volume de données par nœud. Le chapitre IV doit le dire
explicitement plutôt que d'affirmer un gain général : c'est un résultat
nuancé, et un résultat nuancé honnêtement rapporté vaut mieux qu'une
affirmation que le jury pourra contredire.

Le nombre de paramètres du modèle dense est de **1 352**, non d'environ 2 000
comme indiqué en II.3.2. Corriger cette valeur dans le mémoire.

### Sensibilité au seuil τ

| Percentile | Précision | Rappel | F1 |
|---|---|---|---|
| 80 | 0,239 | 0,278 | 0,257 |
| 90 | 0,153 | 0,070 | 0,096 |
| 99 | 0,448 | 0,026 | 0,049 |

Le percentile retenu dans `config.py` (99) privilégie fortement la précision au
détriment du rappel. C'est un arbitrage opérationnel qui doit être discuté au
chapitre IV, pas un réglage technique : dans un contexte où chaque alerte
déclenche un déplacement de maintenance, une précision élevée a une valeur
propre, mais un rappel de 0,026 signifie que 97 % des anomalies passent
inaperçues, ce qui vide le système de son intérêt.

---

## Points à traiter avant les exécutions complètes

**1. Les modèles sont sous-entraînés en mode vérification.** L'AUC-ROC observée
en `--quick` (0,54 à 0,55 sur le corpus complet) est à peine supérieure au
hasard. Sur un sous-ensemble de trois séries avec davantage de rounds, elle
atteint 0,79 à 0,88. Il faut donc des exécutions complètes avant toute
conclusion, et vérifier que la convergence est atteinte plutôt que supposée.

**2. L'évaluation agrégée mélange des échelles de score.** `evaluate_global`
calibre un seuil par client puis agrège les scores centrés (`score − τ`). Les
erreurs de reconstruction n'ayant pas la même amplitude d'un client à l'autre,
cette agrégation est imparfaite. Deux alternatives à examiner : rapporter les
métriques par client puis moyenner, ou normaliser les scores par l'écart-type
de l'erreur de validation locale. Ce choix affecte directement les résultats
de H2 et doit être justifié dans le mémoire.

**3. FedProx est environ quatre fois plus lent que FedAvg**, en raison de la
boucle de gradient explicite nécessaire au terme proximal. Compter ce facteur
dans la planification des exécutions.

**4. Flower n'est pas utilisé dans la boucle actuelle.** La fédération est
implémentée directement dans `federated.py`, ce qui la rend plus rapide et
nettement plus simple à déboguer. Deux options cohérentes : soit ajouter un
adaptateur Flower (une classe `NumPyClient` enveloppant les modèles existants)
et vérifier que les deux implémentations donnent les mêmes résultats, soit
corriger les chapitres II et III qui annoncent Flower. Ne pas laisser l'écart
entre le texte et le code.

**5. La quantification et le déploiement ESP32 ne sont pas encore implémentés.**
C'est l'étape suivante, nécessaire à H1.

---

## Estimation des temps d'exécution

Mesures faites sur ce conteneur, à titre indicatif. Une machine récente sera
sensiblement plus rapide.

| Expérimentation | Configuration complète | Estimation |
|---|---|---|
| `data`, `communication` | — | < 1 min |
| `threshold` | 25 époques | ~2 min |
| `h2` | 2 partitions × 4 configs × 5 graines | 6 – 10 h |
| `h3` | 2 modes × 2 stratégies × 6 taux × 5 graines | 10 – 15 h |
| `h4` | 5 graines | 1 – 2 h |

Lancer `h2` et `h3` séparément, la nuit, en redirigeant la sortie vers un
fichier journal. Les résultats intermédiaires ne sont pas sauvegardés en cours
d'exécution : en cas d'interruption, l'expérimentation reprend de zéro. Ajouter
une sauvegarde par graine est une amélioration à envisager si les exécutions
s'avèrent fragiles.
# fedftth

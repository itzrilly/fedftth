"""
Chargement, pretraitement et partitionnement federe du corpus NAB.

Implemente les sections III.1 (donnees), III.2 (pretraitement) et III.3.2
(partitionnement federe) du memoire.
"""
import json
import math
import os
import urllib.request

import numpy as np
import pandas as pd

import config

NAB_RAW = "https://raw.githubusercontent.com/numenta/NAB/master"


# --------------------------------------------------------------------------
# Telechargement
# --------------------------------------------------------------------------
def download_nab(series_list, dest=config.NAB_DIR, verbose=True):
    """Telecharge les series NAB et le fichier d'annotations si absents."""
    os.makedirs(dest, exist_ok=True)
    labels_path = os.path.join(dest, "combined_windows.json")
    if not os.path.exists(labels_path):
        urllib.request.urlretrieve(f"{NAB_RAW}/labels/combined_windows.json",
                                   labels_path)
        if verbose:
            print("  annotations telechargees")
    for rel in series_list:
        path = os.path.join(dest, rel)
        if os.path.exists(path):
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(f"{NAB_RAW}/data/{rel}", path)
        if verbose:
            print(f"  {rel} telecharge")


def load_labels(dest=config.NAB_DIR):
    with open(os.path.join(dest, "combined_windows.json")) as fh:
        return json.load(fh)


# --------------------------------------------------------------------------
# Chargement d'une serie
# --------------------------------------------------------------------------
def load_series(rel, labels, dest=config.NAB_DIR):
    """
    Charge une serie NAB et construit l'etiquette ponctuelle d'anomalie.

    Retourne (timestamps, values, point_labels) ou point_labels[i] vaut 1 si
    l'instant i tombe dans une fenetre d'anomalie annotee.
    """
    df = pd.read_csv(os.path.join(dest, rel), parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    ts = df["timestamp"].to_numpy()
    values = df["value"].to_numpy(dtype=np.float64)

    point_labels = np.zeros(len(df), dtype=np.int8)
    for start, end in labels.get(rel, []):
        start = pd.Timestamp(start)
        end = pd.Timestamp(end)
        mask = (df["timestamp"] >= start) & (df["timestamp"] <= end)
        point_labels[mask.to_numpy()] = 1

    return ts, values, point_labels


def probation_length(n, percent=config.PROBATION_PERCENT):
    """
    Periode probatoire NAB : min(percent * N, percent * 5000) points.

    NOTE memoire : verifier la definition exacte dans nab/util.py du depot
    avant de citer cette formule.
    """
    return int(min(math.floor(percent * n), percent * 5000))


# --------------------------------------------------------------------------
# Nettoyage et fenetrage
# --------------------------------------------------------------------------
def clean_series(ts, values, point_labels, max_gap=3):
    """
    Interpole les valeurs manquantes isolees. Les series NAB sont deja
    completes ; cette fonction protege contre un corpus etendu ulterieurement.
    """
    s = pd.Series(values)
    if s.isna().any():
        s = s.interpolate(limit=max_gap, limit_area="inside")
        keep = ~s.isna().to_numpy()
        return ts[keep], s.to_numpy()[keep], point_labels[keep]
    return ts, values, point_labels


def make_windows(values, point_labels, w=config.WINDOW_SIZE, stride=1):
    """
    Decoupe la serie en fenetres glissantes.

    Une fenetre est etiquetee anormale si elle recouvre au moins un point
    annote comme anormal (cf. III.2.3).
    """
    n = len(values)
    if n < w:
        return np.empty((0, w)), np.empty(0, dtype=np.int8), np.empty(0, dtype=int)

    starts = np.arange(0, n - w + 1, stride)
    X = np.stack([values[i:i + w] for i in starts])
    y = np.array([int(point_labels[i:i + w].any()) for i in starts],
                 dtype=np.int8)
    # index du dernier point de chaque fenetre : sert au calcul du delai
    end_idx = starts + w - 1
    return X, y, end_idx


def chronological_split(X, y, end_idx, train_frac=config.TRAIN_FRAC,
                        val_frac=config.VAL_FRAC):
    """
    Partition chronologique train / validation / test (III.2.5).

    Aucun melange : un decoupage aleatoire ferait fuiter le futur vers le passe.
    """
    n = len(X)
    i_tr = int(n * train_frac)
    i_va = int(n * (train_frac + val_frac))
    return (
        (X[:i_tr], y[:i_tr], end_idx[:i_tr]),
        (X[i_tr:i_va], y[i_tr:i_va], end_idx[i_tr:i_va]),
        (X[i_va:], y[i_va:], end_idx[i_va:]),
    )


# --------------------------------------------------------------------------
# Normalisation locale
# --------------------------------------------------------------------------
class LocalScaler:
    """
    Normalisation centree reduite estimee sur les seules donnees
    d'entrainement locales (III.2.2).

    L'estimation globale constituerait une fuite d'information entre noeuds,
    contraire a l'hypothese de non-centralisation (II.1.2).
    """

    def __init__(self):
        self.mean_ = 0.0
        self.std_ = 1.0

    def fit(self, X):
        self.mean_ = float(np.mean(X))
        self.std_ = float(np.std(X))
        if self.std_ < 1e-8:
            self.std_ = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# --------------------------------------------------------------------------
# Construction du jeu federe
# --------------------------------------------------------------------------
def _series_bundle(rel, labels, w, stride_train, stride_eval):
    """Charge une serie et retourne ses partitions fenetrees."""
    ts, values, pl = load_series(rel, labels)
    ts, values, pl = clean_series(ts, values, pl)

    # la periode probatoire est exclue de l'evaluation, conformement a NAB
    p = probation_length(len(values))

    X, y, idx = make_windows(values, pl, w=w, stride=stride_train)
    # on retire les fenetres entierement contenues dans la periode probatoire
    keep = idx >= p
    return chronological_split(X[keep], y[keep], idx[keep])


def build_central_dataset(series_list=None, w=config.WINDOW_SIZE):
    """
    Jeu de donnees centralise : toutes les series agregees.

    Configuration de reference (III.3.4), qui viole l'hypothese de
    non-centralisation et sert de borne superieure de performance.
    """
    series_list = series_list or (config.SERIES_WITH_ANOMALIES
                                  + config.SERIES_NO_ANOMALY)
    labels = load_labels()
    tr, va, te = [], [], []
    for rel in series_list:
        a, b, c = _series_bundle(rel, labels, w,
                                 config.STRIDE_TRAIN, config.STRIDE_EVAL)
        tr.append(a)
        va.append(b)
        te.append(c)

    def _cat(parts):
        return (np.concatenate([p[0] for p in parts]),
                np.concatenate([p[1] for p in parts]),
                np.concatenate([p[2] for p in parts]))

    return _cat(tr), _cat(va), _cat(te)


def build_federated_dataset(n_clients=config.N_CLIENTS, iid=True,
                            w=config.WINDOW_SIZE, seed=0,
                            series_list=None):
    """
    Construit le partitionnement federe (III.3.2).

    iid=True  : les fenetres de toutes les series sont melangees puis
                reparties uniformement. Cas favorable, peu representatif.
    iid=False : chaque client recoit les fenetres d'un sous-ensemble
                restreint de series. Les distributions locales different,
                ce qui reproduit la situation visee (segments urbains,
                peripheriques, equipements anciens).

    Retourne une liste de n_clients dictionnaires
    {train, val, test, scaler}.
    """
    rng = np.random.default_rng(seed)
    series_list = series_list or (config.SERIES_WITH_ANOMALIES
                                  + config.SERIES_NO_ANOMALY)
    labels = load_labels()

    bundles = {rel: _series_bundle(rel, labels, w,
                                   config.STRIDE_TRAIN, config.STRIDE_EVAL)
               for rel in series_list}

    clients = [{"train": [], "val": [], "test": []} for _ in range(n_clients)]

    if iid:
        # concatenation puis repartition uniforme, en preservant l'ordre
        # chronologique a l'interieur de chaque partition
        for split_name, pos in (("train", 0), ("val", 1), ("test", 2)):
            Xs = np.concatenate([bundles[r][pos][0] for r in series_list])
            ys = np.concatenate([bundles[r][pos][1] for r in series_list])
            ids = np.concatenate([bundles[r][pos][2] for r in series_list])
            order = rng.permutation(len(Xs))
            for k, chunk in enumerate(np.array_split(order, n_clients)):
                chunk = np.sort(chunk)
                clients[k][split_name].append((Xs[chunk], ys[chunk], ids[chunk]))
    else:
        # chaque client recoit un sous-ensemble de series
        assignment = {k: [] for k in range(n_clients)}
        shuffled = list(series_list)
        rng.shuffle(shuffled)
        for i, rel in enumerate(shuffled):
            assignment[i % n_clients].append(rel)
        for k, rels in assignment.items():
            if not rels:                       # client sans serie attribuee
                rels = [shuffled[k % len(shuffled)]]
            for split_name, pos in (("train", 0), ("val", 1), ("test", 2)):
                clients[k][split_name].append(
                    (np.concatenate([bundles[r][pos][0] for r in rels]),
                     np.concatenate([bundles[r][pos][1] for r in rels]),
                     np.concatenate([bundles[r][pos][2] for r in rels]))
                )

    # fusion, normalisation locale, filtrage semi-supervise
    out = []
    for k in range(n_clients):
        rec = {}
        for split_name in ("train", "val", "test"):
            parts = clients[k][split_name]
            rec[split_name] = (
                np.concatenate([p[0] for p in parts]),
                np.concatenate([p[1] for p in parts]),
                np.concatenate([p[2] for p in parts]),
            )
        scaler = LocalScaler().fit(rec["train"][0])
        for split_name in ("train", "val", "test"):
            X, y, idx = rec[split_name]
            rec[split_name] = (scaler.transform(X), y, idx)
        rec["scaler"] = scaler
        out.append(rec)
    return out


def normal_only(X, y):
    """
    Filtre semi-supervise : seules les fenetres normales servent a
    l'entrainement des autoencodeurs (III.2.5).
    """
    return X[y == 0]


def dataset_summary(clients):
    """Tableau recapitulatif du partitionnement, a reporter au chapitre IV."""
    rows = []
    for k, c in enumerate(clients):
        Xtr, ytr, _ = c["train"]
        Xte, yte, _ = c["test"]
        rows.append({
            "client": k,
            "n_train": len(Xtr),
            "n_train_normal": int((ytr == 0).sum()),
            "n_test": len(Xte),
            "n_test_anomaly": int((yte == 1).sum()),
            "taux_anomalie_test": round(float((yte == 1).mean()), 4),
        })
    return pd.DataFrame(rows)

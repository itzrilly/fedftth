"""
Correctif v2 : normalisation par serie et partitionnement proportionnel.

Ce module ne modifie aucun fichier existant. Il fournit une construction du
jeu federe corrigee sur deux points, et un runner H2 qui l'utilise.

------------------------------------------------------------------------
Probleme 1 : normalisation
------------------------------------------------------------------------
data.py estime une seule moyenne et un seul ecart-type par noeud, sur
l'ensemble de ses fenetres. Lorsqu'un noeud detient des series d'echelles
incomparables (trafic en milliers, taux d'occupation entre 0 et 100,
temperatures autour de 80), la variance inter-series ecrase la variance
intra-serie, qui est pourtant le signal recherche. Le modele apprend alors
a distinguer les series entre elles plutot qu'a reconstruire leur dynamique.

Correction : les statistiques de normalisation sont estimees par serie ET
par noeud, sur les seules fenetres d'entrainement locales. L'hypothese de
non-centralisation posee en II.1.2 est preservee : aucune statistique ne
traverse la frontiere d'un noeud.

------------------------------------------------------------------------
Probleme 2 : partitionnement non-IID
------------------------------------------------------------------------
data.py attribue a chaque noeud des series entierement disjointes des
autres. Ce regime de cloisonnement total ne correspond pas au cas d'usage :
dans un reseau FTTH, tous les noeuds supervisent les memes types de
metriques, avec des caracteristiques locales differentes.

Correction : chaque serie est repartie entre TOUS les noeuds selon des
proportions tirees d'une loi de Dirichlet de parametre alpha. Un alpha
faible produit des proportions tres desequilibrees, un alpha eleve des
proportions proches de l'uniforme. Les noeuds partagent donc le meme
ensemble de metriques mais en volumes et sur des periodes differentes.

------------------------------------------------------------------------
Choix de mise en oeuvre : tirage aleatoire a l'interieur de chaque serie
------------------------------------------------------------------------
L'attribution se fait par tirage aleatoire des fenetres de chaque serie, et
non par blocs temporels contigus. Deux raisons.

La premiere est statistique. Les anomalies de NAB sont groupees en episodes
temporels : attribuer a chaque noeud une tranche de temps distincte
concentre les episodes chez quelques noeuds et en prive les autres, au point
que certains ne detiennent aucune anomalie en test et deviennent
inevaluables. Le partitionnement IID, qui doit par definition produire des
distributions locales identiques, serait alors le plus heterogene des deux.

La seconde tient au cas d'usage. Les noeuds d'un reseau FTTH supervisent des
segments distincts pendant la MEME periode, et non des periodes differentes
du meme segment. L'heterogeneite realiste porte sur le melange de metriques
detenu par chaque noeud, ce que produisent les proportions de Dirichlet
tirees serie par serie, et non sur le decoupage temporel.

Les indices attribues a un noeud sont ensuite ordonnes, de sorte que chaque
noeud conserve une vue chronologique de ses propres fenetres.

Usage :
    python patch_v2.py --quick          # verification, quelques minutes
    python patch_v2.py                  # H2 corrige, environ 4 a 5 heures
    python patch_v2.py --alpha 0.1      # heterogeneite plus marquee
    python patch_v2.py --data-only      # tableau de partitionnement seul
"""
import argparse
import os
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd

import config
import data as data_mod
import federated as fed
import metrics as metrics_mod

RESULTS_DIR = "results"

ALPHA_DEFAULT = 0.5        # parametre de concentration de Dirichlet
UNIFORM_FLOOR = 0.05       # part minimale garantie a chaque noeud
MIN_TRAIN_PER_SERIES = 32  # en deca, la serie est ecartee pour ce noeud

# grille reduite : le cout d'une campagne complete (5 graines, 50 rounds)
# depasse douze heures sur la machine utilisee
SEEDS_V2 = [0, 1, 2]
ROUNDS_V2 = 30
CENTRAL_EPOCHS_V2 = 25


# ==========================================================================
# Partitionnement
# ==========================================================================
def _assign(n, props, order, rng):
    """
    Repartit n fenetres entre les noeuds selon props, par tirage aleatoire.

    Retourne un indice de fenetres par noeud. Le reste de la division est
    distribue un a un, de sorte que la somme des effectifs vaut exactement n :
    aucune fenetre n'est perdue ni dupliquee. Les indices de chaque noeud sont
    ordonnes, ce qui preserve sa vue chronologique.
    """
    K = len(props)
    counts = np.floor(np.asarray(props, dtype=float) * n).astype(int)
    rem = int(n - counts.sum())
    for i in range(rem):
        counts[order[i % K]] += 1
    perm = rng.permutation(n)
    out, pos = {}, 0
    for k in order:
        k = int(k)
        c = int(counts[k])
        out[k] = np.sort(perm[pos:pos + c])
        pos += c
    return out


def _proportions(n_clients, iid, alpha, rng):
    """
    Proportions attribuees aux noeuds pour une serie donnee.

    En IID, les proportions sont uniformes. En non-IID, elles suivent une loi
    de Dirichlet melangee a une composante uniforme : ce plancher garantit
    qu'aucun noeud ne se retrouve totalement prive d'une metrique, situation
    qui ne correspondrait a aucun deploiement reel.
    """
    if iid:
        return np.ones(n_clients) / n_clients
    p = rng.dirichlet(alpha * np.ones(n_clients))
    return (1.0 - UNIFORM_FLOOR) * p + UNIFORM_FLOOR / n_clients


# ==========================================================================
# Construction du jeu federe
# ==========================================================================
def build_federated_dataset_v2(n_clients=None, iid=True, seed=0,
                               alpha=ALPHA_DEFAULT, w=None,
                               series_list=None,
                               min_train=MIN_TRAIN_PER_SERIES):
    """
    Construit le partitionnement federe corrige.

    Retourne une liste de n_clients dictionnaires de meme structure que celle
    produite par data.build_federated_dataset, utilisable telle quelle par
    federated.py : cles train, val et test, chacune un triplet (X, y, idx).

    Deux cles supplementaires sont ajoutees a des fins de documentation :
    series (les series detenues par le noeud) et scalers (leurs statistiques
    de normalisation).
    """
    n_clients = n_clients or config.N_CLIENTS
    w = w or config.WINDOW_SIZE
    rng = np.random.default_rng(seed)
    series_list = series_list or (config.SERIES_WITH_ANOMALIES
                                  + config.SERIES_NO_ANOMALY)
    labels = data_mod.load_labels()

    acc = [{"train": [], "val": [], "test": [], "series": [], "scalers": {}}
           for _ in range(n_clients)]

    for rel in series_list:
        tr, va, te = data_mod._series_bundle(
            rel, labels, w, config.STRIDE_TRAIN, config.STRIDE_EVAL)

        props = _proportions(n_clients, iid, alpha, rng)
        # memes proportions pour les trois partitions : la part d'une serie
        # detenue par un noeud est la meme en entrainement, validation et test
        order = rng.permutation(n_clients)
        b_tr = _assign(len(tr[0]), props, order, rng)
        b_va = _assign(len(va[0]), props, order, rng)
        b_te = _assign(len(te[0]), props, order, rng)

        for k in range(n_clients):
            Xtr = tr[0][b_tr[k]]
            if len(Xtr) < min_train:
                # part trop faible pour estimer une normalisation fiable :
                # la serie est ecartee pour ce noeud, ainsi que sa validation
                # et son test, afin de ne jamais evaluer sur des donnees
                # normalisees par des statistiques etrangeres
                continue

            mu = float(Xtr.mean())
            sd = float(Xtr.std())
            if sd < 1e-12:
                sd = 1.0

            for split, bundle, blk in (("train", tr, b_tr),
                                       ("val", va, b_va),
                                       ("test", te, b_te)):
                sel = blk[k]
                if len(sel) == 0:
                    continue
                acc[k][split].append(
                    ((bundle[0][sel] - mu) / sd, bundle[1][sel], bundle[2][sel]))

            acc[k]["series"].append(rel)
            acc[k]["scalers"][rel] = (mu, sd)

    clients = []
    for k in range(n_clients):
        rec = {"series": acc[k]["series"], "scalers": acc[k]["scalers"]}
        for split in ("train", "val", "test"):
            parts = acc[k][split]
            if parts:
                rec[split] = (np.concatenate([p[0] for p in parts]),
                              np.concatenate([p[1] for p in parts]),
                              np.concatenate([p[2] for p in parts]))
            else:
                rec[split] = (np.empty((0, w)), np.empty(0, dtype=np.int8),
                              np.empty(0, dtype=int))
        clients.append(rec)

    vides = [k for k, c in enumerate(clients)
             if len(c["train"][0]) == 0 or len(c["test"][0]) == 0]
    if vides:
        print(f"  avertissement : noeuds sans donnees exploitables {vides} "
              f"(alpha={alpha} trop faible) ; ils seront ignores a l'evaluation")
    return clients


def summary_v2(clients):
    """Tableau descriptif du partitionnement, a reporter au chapitre IV."""
    rows = []
    for k, c in enumerate(clients):
        Xtr, ytr, _ = c["train"]
        Xte, yte, _ = c["test"]
        rows.append({
            "client": k,
            "n_series": len(c["series"]),
            "n_train": len(Xtr),
            "n_train_normal": int((ytr == 0).sum()) if len(ytr) else 0,
            "n_test": len(Xte),
            "n_test_anomaly": int((yte == 1).sum()) if len(yte) else 0,
            "taux_anomalie_test": round(float((yte == 1).mean()), 4) if len(yte) else 0.0,
        })
    return pd.DataFrame(rows)


# ==========================================================================
# Evaluation corrigee
# ==========================================================================
def evaluate_v2(model, clients, per_client_models=False,
                percentile=None):
    """
    Evalue un detecteur en corrigeant le calcul de l'AUC.

    Les erreurs de reconstruction n'ont pas la meme amplitude d'un noeud a
    l'autre. Mettre en commun des scores seulement recentres sur le seuil
    local corrompt le classement global, dont l'AUC depend : l'AUC ainsi
    obtenue varie avec le seuil retenu, ce qui est impossible pour une AUC
    correctement calculee.

    Deux corrections sont appliquees. Les scores sont reduits par l'ecart-type
    local des erreurs de validation normales, ce qui ne change aucune decision
    mais retablit la comparabilite des rangs. Et l'AUC est en outre calculee
    par noeud puis moyennee, valeur qui est celle a rapporter.
    """
    percentile = percentile or config.THRESHOLD_PERCENTILE
    y_all, sc_all, per = [], [], []

    for i, c in enumerate(clients):
        m = model[i] if per_client_models else model
        Xva, yva, _ = c["val"]
        Xte, yte, _ = c["test"]
        if len(Xte) == 0 or len(Xva) == 0:
            continue

        s_va = m.score(Xva)
        tau = metrics_mod.select_threshold(s_va, yva, percentile=percentile)
        normals = s_va[yva == 0] if (yva == 0).any() else s_va
        sd = float(np.std(normals)) or 1.0

        s_te = (m.score(Xte) - tau) / sd
        y_all.append(yte)
        sc_all.append(s_te)
        per.append(metrics_mod.classification_metrics(yte, s_te, 0.0))

    if not y_all:
        return {"f1": float("nan")}

    res = metrics_mod.classification_metrics(
        np.concatenate(y_all), np.concatenate(sc_all), 0.0)
    # valeurs non ponderees : chaque noeud compte autant, quel que soit son volume
    res["f1_moy_par_client"] = round(
        float(np.mean([r["f1"] for r in per])), 4)
    res["auc_moy_par_client"] = round(
        float(np.nanmean([r["auc_roc"] for r in per])), 4)
    res["n_clients_evalues"] = len(per)
    return res


# ==========================================================================
# Campagne H2
# ==========================================================================
def run_h2_v2(quick=False, alpha=ALPHA_DEFAULT, model_name="dense_ae"):
    seeds = [0] if quick else SEEDS_V2
    n_clients = 5 if quick else config.N_CLIENTS
    n_rounds = 5 if quick else ROUNDS_V2
    local_epochs = 1 if quick else config.LOCAL_EPOCHS
    central_epochs = 5 if quick else CENTRAL_EPOCHS_V2

    rows = []
    for iid in (True, False):
        tag = "IID" if iid else f"non-IID (alpha={alpha})"
        per_conf = {"centralise": [], "local": [], "fedavg": [], "fedprox": []}

        for seed in seeds:
            t0 = time.time()
            clients = build_federated_dataset_v2(
                n_clients=n_clients, iid=iid, seed=seed, alpha=alpha)

            cm = fed.train_centralized(clients, model_name, seed=seed,
                                       epochs=central_epochs)
            per_conf["centralise"].append(evaluate_v2(cm, clients))

            lms = fed.train_local_only(clients, model_name, seed=seed,
                                       epochs=central_epochs)
            per_conf["local"].append(
                evaluate_v2(lms, clients, per_client_models=True))

            for strat in ("fedavg", "fedprox"):
                gm, _ = fed.train_federated(
                    clients, model_name, strat,
                    n_rounds=n_rounds, local_epochs=local_epochs,
                    seed=seed, eval_every=max(1, n_rounds), verbose=False)
                per_conf[strat].append(evaluate_v2(gm, clients))

            print(f"  [{tag}] graine {seed} terminee en {time.time()-t0:.0f}s",
                  flush=True)

        for conf, results in per_conf.items():
            agg = metrics_mod.aggregate_seeds(results)
            agg["auc_par_client_moy"] = round(float(np.mean(
                [r["auc_moy_par_client"] for r in results])), 4)
            agg["f1_par_client_moy"] = round(float(np.mean(
                [r["f1_moy_par_client"] for r in results])), 4)
            rows.append({"modele": model_name, "partition": tag,
                         "configuration": conf, **agg})

    df = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "tableau_h2_v2.csv")
    df.to_csv(path, index=False)
    print(f"\n>>> {path}")
    print(df.to_string(index=False))

    # verdict H2 au regard des criteres de III.4.4
    print("\n--- H2 ---")
    for tag in df["partition"].unique():
        sub = df[df["partition"] == tag].set_index("configuration")
        if not {"centralise", "local", "fedavg"} <= set(sub.index):
            continue
        c = sub.loc["centralise", "f1_moy"]
        l = sub.loc["local", "f1_moy"]
        print(f"  {tag}")
        for strat in ("fedavg", "fedprox"):
            if strat not in sub.index:
                continue
            f = sub.loc[strat, "f1_moy"]
            print(f"    {strat:8s} ecart au centralise {(c-f)*100:+5.1f} pts | "
                  f"gain sur le local {(f-l)*100:+5.1f} pts")
    print("\n  Criteres (III.4.4) : ecart au centralise < 5 pts en IID,")
    print("  < 10 pts en non-IID ; gain sur le purement local > 5 pts.")
    return df


def run_data_only(alpha=ALPHA_DEFAULT, n_clients=None, seed=0):
    """Produit le tableau de partitionnement sans lancer d'entrainement."""
    n_clients = n_clients or config.N_CLIENTS
    frames = []
    for iid in (True, False):
        clients = build_federated_dataset_v2(
            n_clients=n_clients, iid=iid, seed=seed, alpha=alpha)
        df = summary_v2(clients)
        df.insert(0, "partition", "IID" if iid else f"non-IID (alpha={alpha})")
        frames.append(df)
    out = pd.concat(frames)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "tableau_partitionnement_v2.csv")
    out.to_csv(path, index=False)
    print(f"\n>>> {path}")
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="execution de verification, resultats non publiables")
    ap.add_argument("--alpha", type=float, default=ALPHA_DEFAULT,
                    help="concentration de Dirichlet ; plus faible = plus heterogene")
    ap.add_argument("--data-only", action="store_true",
                    help="tableau de partitionnement seul, sans entrainement")
    args = ap.parse_args()

    data_mod.download_nab(config.SERIES_WITH_ANOMALIES
                          + config.SERIES_NO_ANOMALY)

    if args.data_only:
        run_data_only(alpha=args.alpha)
    else:
        run_h2_v2(quick=args.quick, alpha=args.alpha)
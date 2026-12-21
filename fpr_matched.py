"""
Comparaison a taux de faux positifs egal (H4) et correction du calcul d'AUC.

Ce module complete le banc existant sans modifier les fichiers deja en place.
Il repond a deux problemes identifies sur les resultats de H4 :

1. Le detecteur federe et le detecteur a seuils fixes etaient compares a des
   points de fonctionnement differents. Un detecteur qui alerte plus souvent
   detecte plus tot ET produit plus de fausses alertes : la comparaison ne
   mesurait donc pas la qualite du modele. On calibre ici les deux detecteurs
   au MEME taux de faux positifs sur la validation, puis on compare rappel et
   delai a faux positifs egaux.

2. L'AUC-ROC agregee etait sous-estimee. Les erreurs de reconstruction n'ont
   pas la meme amplitude d'un noeud a l'autre ; mettre en commun des scores
   seulement centres (score - tau) corrompt le classement global sur lequel
   l'AUC est calculee. On divise desormais par l'ecart-type local des scores
   de validation normaux. Cette division ne change aucune decision (le seuil
   reste 0 apres centrage) mais retablit la comparabilite des rangs.

Usage :
    python fpr_matched.py            # execution complete
    python fpr_matched.py --quick    # verification rapide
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
import models as models_mod

RESULTS_DIR = "results"

# Grille de taux de faux positifs vises. Chaque valeur correspond a un point
# de fonctionnement auquel les deux detecteurs sont compares.
FPR_GRID = [0.02, 0.05, 0.10, 0.15, 0.20]


# --------------------------------------------------------------------------
# Calibrage
# --------------------------------------------------------------------------
def threshold_at_fpr(scores_val, y_val, target_fpr):
    """
    Seuil produisant le taux de faux positifs vise sur les fenetres normales
    de validation.

    Le taux de faux positifs est la proportion de fenetres NORMALES signalees.
    Prendre le percentile (1 - cible) des scores normaux de validation donne
    donc, par construction, ce taux sur la validation. Le taux obtenu sur le
    test differe legerement : il est rapporte explicitement afin que la
    correspondance entre detecteurs soit verifiable.
    """
    if len(scores_val) == 0:
        return np.inf
    normals = scores_val if y_val is None else scores_val[y_val == 0]
    if len(normals) == 0:
        normals = scores_val
    target_fpr = float(np.clip(target_fpr, 1e-6, 1.0))
    return float(np.percentile(normals, 100.0 * (1.0 - target_fpr)))


def _local_spread(scores_val, y_val):
    """Ecart-type des scores normaux de validation, utilise pour la reduction."""
    normals = scores_val if y_val is None else scores_val[y_val == 0]
    if len(normals) == 0:
        normals = scores_val
    s = float(np.std(normals)) if len(normals) else 1.0
    return s if s > 1e-12 else 1.0


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def evaluate_at_fpr(model, clients, target_fpr, per_client_models=False):
    """
    Evalue un detecteur calibre au taux de faux positifs vise.

    model : un detecteur unique, ou une liste de detecteurs (un par client)
            si per_client_models vaut True.

    Retourne les metriques agregees ainsi que le detail par client.
    """
    y_all, sc_all, rows = [], [], []

    for i, c in enumerate(clients):
        m = model[i] if per_client_models else model
        Xva, yva, _ = c["val"]
        Xte, yte, _ = c["test"]
        if len(Xte) == 0:
            continue

        s_va = m.score(Xva)
        tau = threshold_at_fpr(s_va, yva, target_fpr)
        sd = _local_spread(s_va, yva)

        # centrage puis reduction : la decision (seuil 0) est inchangee,
        # mais les rangs deviennent comparables entre noeuds
        s_te = (m.score(Xte) - tau) / sd

        sc_all.append(s_te)
        y_all.append(yte)

        r = metrics_mod.classification_metrics(yte, s_te, 0.0)
        r.update({"client": i, "seuil": tau, "echelle": sd})
        rows.append(r)

    if not y_all:
        return {"f1": float("nan")}, pd.DataFrame()

    y_true = np.concatenate(y_all)
    scores = np.concatenate(sc_all)

    agg = metrics_mod.classification_metrics(y_true, scores, 0.0)
    agg.update(metrics_mod.detection_delay(y_true, scores, 0.0, None))
    agg["fpr_vise"] = target_fpr
    # moyennes non ponderees : chaque noeud compte autant, quel que soit
    # son volume de donnees
    agg["f1_moy_par_client"] = round(float(np.mean([r["f1"] for r in rows])), 4)
    agg["auc_moy_par_client"] = round(
        float(np.nanmean([r["auc_roc"] for r in rows])), 4)
    return agg, pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Experimentation
# --------------------------------------------------------------------------
def run(quick=False):
    seeds = [0] if quick else config.SEEDS
    n_clients = 5 if quick else config.N_CLIENTS
    n_rounds = 5 if quick else config.N_ROUNDS
    local_epochs = 1 if quick else config.LOCAL_EPOCHS
    grid = [0.05, 0.10, 0.20] if quick else FPR_GRID

    rows, detail = [], []

    for seed in seeds:
        t0 = time.time()
        clients = data_mod.build_federated_dataset(
            n_clients=n_clients, iid=False, seed=seed)

        # detecteur federe
        gm, _ = fed.train_federated(
            clients, "dense_ae", "fedavg",
            n_rounds=n_rounds, local_epochs=local_epochs,
            seed=seed, eval_every=max(1, n_rounds), verbose=False)

        # ligne de base : seuils fixes, entrainee sur les memes donnees
        base = models_mod.FixedThresholdDetector(k=3.0)
        base.fit(np.concatenate([
            data_mod.normal_only(c["train"][0], c["train"][1])
            for c in clients]))

        for target in grid:
            for label, m in (("fedavg_dense_ae", gm), ("seuils_fixes", base)):
                agg, per = evaluate_at_fpr(m, clients, target)
                agg.update({"graine": seed, "configuration": label})
                rows.append(agg)
                per.insert(0, "configuration", label)
                per.insert(0, "fpr_vise", target)
                per.insert(0, "graine", seed)
                detail.append(per)

        print(f"  graine {seed} terminee en {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    full = os.path.join(RESULTS_DIR, "tableau_h4_fpr_egal_detail.csv")
    pd.concat(detail).to_csv(full, index=False)
    df.to_csv(os.path.join(RESULTS_DIR, "tableau_h4_fpr_egal_brut.csv"),
              index=False)

    # synthese : moyenne sur les graines, par point de fonctionnement
    keep = ["precision", "rappel", "f1", "auc_roc", "taux_faux_positifs",
            "delai_moyen", "taux_detection_episodes", "f1_moy_par_client",
            "auc_moy_par_client"]
    keep = [k for k in keep if k in df.columns]
    synth = (df.groupby(["fpr_vise", "configuration"])[keep]
               .mean().round(4).reset_index())
    path = os.path.join(RESULTS_DIR, "tableau_h4_fpr_egal.csv")
    synth.to_csv(path, index=False)

    print(f"\n>>> {path}")
    print(synth.to_string(index=False))

    # verdict H4 a faux positifs egaux
    print("\n--- H4 a taux de faux positifs egal ---")
    for target in grid:
        sub = synth[synth["fpr_vise"] == target].set_index("configuration")
        if len(sub) < 2:
            continue
        f = sub.loc["fedavg_dense_ae"]
        b = sub.loc["seuils_fixes"]
        d_gain = (1 - f["delai_moyen"] / b["delai_moyen"]) * 100 \
            if b["delai_moyen"] and not np.isnan(b["delai_moyen"]) else float("nan")
        r_gain = (f["rappel"] - b["rappel"]) * 100
        print(f"  FPR={target:.2f}  obtenu fed={f['taux_faux_positifs']:.3f} "
              f"base={b['taux_faux_positifs']:.3f} | "
              f"delai {d_gain:+.1f}%  rappel {r_gain:+.1f} points")

    print("\nRappel du critere (III.4.4) : reduction du delai d'au moins 20 %.")
    print("A faux positifs egaux, le critere sur les fausses alertes n'a plus")
    print("lieu d'etre : il est remplace par le gain en rappel a FPR identique.")
    return synth


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    data_mod.download_nab(config.SERIES_WITH_ANOMALIES
                          + config.SERIES_NO_ANOMALY)
    run(quick=args.quick)
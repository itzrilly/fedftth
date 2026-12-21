"""
Script principal d'experimentation.

Produit les tableaux de resultats du chapitre IV sous forme de fichiers CSV
dans results/. Chaque experimentation correspond a une hypothese.

Usage :
    python run_experiments.py --exp data        # tableau de partitionnement
    python run_experiments.py --exp threshold   # sensibilite au seuil tau
    python run_experiments.py --exp h2 --quick  # federe vs centralise vs local
    python run_experiments.py --exp h3 --quick  # robustesse aux deconnexions
    python run_experiments.py --exp h4 --quick  # apport sur les seuils fixes
    python run_experiments.py --exp all

L'option --quick reduit le nombre de rounds, d'epoques et de graines pour
une execution de verification. Les resultats destines au memoire doivent
etre produits sans cette option.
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


def _save(df, name):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{name}.csv")
    df.to_csv(path, index=False)
    print(f"\n>>> {path}")
    print(df.to_string(index=False))
    return path


def _settings(quick):
    if quick:
        return {"n_rounds": 5, "local_epochs": 1, "n_clients": 5,
                "seeds": [0], "central_epochs": 5}
    return {"n_rounds": config.N_ROUNDS, "local_epochs": config.LOCAL_EPOCHS,
            "n_clients": config.N_CLIENTS, "seeds": config.SEEDS,
            "central_epochs": 25}


# ==========================================================================
# Description du partitionnement (tableau descriptif du ch. IV)
# ==========================================================================
def exp_data(quick=False):
    s = _settings(quick)
    frames = []
    for iid in (True, False):
        clients = data_mod.build_federated_dataset(
            n_clients=s["n_clients"], iid=iid, seed=0)
        df = data_mod.dataset_summary(clients)
        df.insert(0, "partition", "IID" if iid else "non-IID")
        frames.append(df)
    return _save(pd.concat(frames), "tableau_partitionnement")


# ==========================================================================
# Sensibilite au seuil tau
# ==========================================================================
def exp_threshold(quick=False):
    """
    Balayage du percentile servant de seuil.

    Point important : un percentile eleve privilegie la precision au
    detriment du rappel. Le choix de tau est un arbitrage operationnel entre
    cout des fausses alertes et cout des pannes non anticipees.
    """
    s = _settings(quick)
    clients = data_mod.build_federated_dataset(
        n_clients=s["n_clients"], iid=False, seed=0)
    Xtr = np.concatenate([data_mod.normal_only(c["train"][0], c["train"][1])
                          for c in clients])
    model = models_mod.DenseAutoencoder(seed=0)
    model.fit(Xtr, epochs=s["central_epochs"], verbose=0)

    rows = []
    for pct in [80, 85, 90, 92, 95, 97, 99]:
        y_all, sc_all = [], []
        for c in clients:
            Xva, yva, _ = c["val"]
            Xte, yte, _ = c["test"]
            tau = metrics_mod.select_threshold(model.score(Xva), yva,
                                               percentile=pct)
            sc_all.append(model.score(Xte) - tau)
            y_all.append(yte)
        res = metrics_mod.classification_metrics(
            np.concatenate(y_all), np.concatenate(sc_all), 0.0)
        rows.append({"percentile": pct, **{k: round(v, 4) for k, v in res.items()
                                           if isinstance(v, float)}})
    return _save(pd.DataFrame(rows), "tableau_sensibilite_seuil")


# ==========================================================================
# H2 : federe vs centralise vs purement local
# ==========================================================================
def exp_h2(quick=False, model_names=("dense_ae",)):
    s = _settings(quick)
    rows = []
    for model_name in model_names:
        for iid in (True, False):
            tag = "IID" if iid else "non-IID"
            per_seed = {"centralise": [], "local": [], "fedavg": [], "fedprox": []}

            for seed in s["seeds"]:
                clients = data_mod.build_federated_dataset(
                    n_clients=s["n_clients"], iid=iid, seed=seed)

                t0 = time.time()
                cm = fed.train_centralized(clients, model_name, seed=seed,
                                           epochs=s["central_epochs"])
                per_seed["centralise"].append(fed.evaluate_global(cm, clients))

                lms = fed.train_local_only(clients, model_name, seed=seed,
                                           epochs=s["central_epochs"])
                per_seed["local"].append(fed.evaluate_local_models(lms, clients))

                for strat in ("fedavg", "fedprox"):
                    gm, _ = fed.train_federated(
                        clients, model_name, strat,
                        n_rounds=s["n_rounds"], local_epochs=s["local_epochs"],
                        seed=seed, eval_every=max(1, s["n_rounds"]),
                        verbose=False)
                    per_seed[strat].append(fed.evaluate_global(gm, clients))

                print(f"  [{model_name}/{tag}] graine {seed} "
                      f"terminee en {time.time()-t0:.0f}s", flush=True)

            for conf, results in per_seed.items():
                agg = metrics_mod.aggregate_seeds(results)
                rows.append({"modele": model_name, "partition": tag,
                             "configuration": conf, **agg})

    df = pd.DataFrame(rows)
    return _save(df, "tableau_h2_configurations")


# ==========================================================================
# H3 : robustesse aux deconnexions
# ==========================================================================
def exp_h3(quick=False, model_name="dense_ae"):
    s = _settings(quick)
    # grille reduite : 3 graines, 4 taux, 30 rounds (cf. IV.4, limites)
    rates = [0.0, 0.2, 0.4] if quick else [0.0, 0.2, 0.35, 0.5]
    if not quick:
        s = dict(s, seeds=[0, 1, 2], n_rounds=30)
    rows = []
    for mode in ("independent", "burst"):
        for strat in ("fedavg", "fedprox"):
            for p in rates:
                results = []
                for seed in s["seeds"]:
                    clients = data_mod.build_federated_dataset(
                        n_clients=s["n_clients"], iid=False, seed=seed)
                    gm, hist = fed.train_federated(
                        clients, model_name, strat,
                        n_rounds=s["n_rounds"], local_epochs=s["local_epochs"],
                        disconnect_rate=p, disconnect_mode=mode,
                        seed=seed, eval_every=max(1, s["n_rounds"]),
                        verbose=False)
                    results.append(fed.evaluate_global(gm, clients))
                agg = metrics_mod.aggregate_seeds(results)
                rows.append({"mode_deconnexion": mode, "strategie": strat,
                             "taux_p": p, **agg})
                print(f"  [{mode}/{strat}] p={p} -> "
                      f"F1={agg.get('f1_moy')}", flush=True)
    return _save(pd.DataFrame(rows), "tableau_h3_deconnexions")


# ==========================================================================
# H4 : apport face aux seuils fixes
# ==========================================================================
def exp_h4(quick=False):
    s = _settings(quick)
    rows = []
    for seed in s["seeds"]:
        clients = data_mod.build_federated_dataset(
            n_clients=s["n_clients"], iid=False, seed=seed)

        gm, _ = fed.train_federated(clients, "dense_ae", "fedavg",
                                    n_rounds=s["n_rounds"],
                                    local_epochs=s["local_epochs"],
                                    seed=seed,
                                    eval_every=max(1, s["n_rounds"]),
                                    verbose=False)
        rows.append({"graine": seed,
                     **fed.evaluate_detailed(gm, clients, "fedavg_dense_ae")})

        base = models_mod.FixedThresholdDetector(k=3.0)
        base.fit(np.concatenate([data_mod.normal_only(c["train"][0],
                                                      c["train"][1])
                                 for c in clients]))
        rows.append({"graine": seed,
                     **fed.evaluate_detailed(base, clients, "seuils_fixes")})
    df = pd.DataFrame(rows)
    return _save(df, "tableau_h4_seuils_fixes")


# ==========================================================================
# Cout de communication
# ==========================================================================
def exp_communication(quick=False):
    s = _settings(quick)
    rows = []
    for name in ("dense_ae", "lstm_ae"):
        m = models_mod.build_model(name, seed=0)
        n_p = m.n_params()
        comm = metrics_mod.communication_volume(n_p, s["n_rounds"],
                                                s["n_clients"])
        rows.append({"modele": name, "n_parametres": n_p, **comm})

    clients = data_mod.build_federated_dataset(n_clients=s["n_clients"],
                                               iid=False, seed=0)
    n_points = sum(len(c["train"][0]) + len(c["test"][0]) for c in clients)
    central = metrics_mod.centralized_volume(n_points, 1)
    rows.append({"modele": "remontee centralisee (reference)",
                 "n_parametres": 0, "total_mo": central["total_mo"]})
    return _save(pd.DataFrame(rows), "tableau_communication")


EXPERIMENTS = {
    "data": exp_data,
    "threshold": exp_threshold,
    "h2": exp_h2,
    "h3": exp_h3,
    "h4": exp_h4,
    "communication": exp_communication,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="data",
                    choices=list(EXPERIMENTS) + ["all"])
    ap.add_argument("--quick", action="store_true",
                    help="execution de verification, resultats non publiables")
    args = ap.parse_args()

    data_mod.download_nab(config.SERIES_WITH_ANOMALIES
                          + config.SERIES_NO_ANOMALY)

    targets = list(EXPERIMENTS) if args.exp == "all" else [args.exp]
    for name in targets:
        print(f"\n{'='*70}\n  {name.upper()}"
              f"{'  (mode verification)' if args.quick else ''}\n{'='*70}")
        t0 = time.time()
        EXPERIMENTS[name](quick=args.quick)
        print(f"\n  termine en {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

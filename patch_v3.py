"""
Campagne H3 : robustesse de la federation aux deconnexions intermittentes.

Reprend le partitionnement et l'evaluation corriges de patch_v2, de sorte que
les resultats de H3 soient directement comparables a ceux de H2.

------------------------------------------------------------------------
Grille
------------------------------------------------------------------------
Deux modes d'indisponibilite (independante et par rafales), deux strategies
d'agregation (FedAvg et FedProx), quatre taux de deconnexion et trois
graines, soit 48 entrainements federes.

La grille initialement prevue en III.3.3 comptait six taux et cinq graines,
soit 120 entrainements. Son cout depassait deux jours d'execution continue
sur la machine utilisee. La reduction porte sur deux points intermediaires
de la courbe et deux graines ; elle preserve les deux modes, les deux
strategies et l'ensemble de la plage de 0 a 50 pour cent.

------------------------------------------------------------------------
Sauvegarde incrementale
------------------------------------------------------------------------
Les resultats sont ecrits apres chaque combinaison, et non a la fin de la
campagne. Une interruption ne fait donc perdre que la combinaison en cours.

Usage :
    python patch_v3.py --quick      # verification, quelques minutes
    python patch_v3.py              # campagne complete
    python patch_v3.py --resume     # reprend en sautant ce qui est deja fait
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
import patch_v2 as pv2

# Acceleration de l'entrainement local FedProx. Sans elle, le pas proximal
# s'execute en mode eager et FedProx est environ douze fois plus lent que
# FedAvg, ce qui porte la campagne a plus de vingt-six heures. Le calcul
# effectue est identique dans les deux cas.
try:
    import fast_prox
    fast_prox.apply()
except Exception as exc:
    print(f"  fast_prox indisponible ({exc}) : FedProx s'executera en mode lent")

RESULTS_DIR = "results"
OUT_CSV = os.path.join(RESULTS_DIR, "tableau_h3_v2.csv")

RATES_V3 = [0.0, 0.2, 0.35, 0.5]
MODES_V3 = ["independent", "burst"]
STRATS_V3 = ["fedavg", "fedprox"]
SEEDS_V3 = [0, 1, 2]
ROUNDS_V3 = 30

ALPHA = pv2.ALPHA_DEFAULT


# --------------------------------------------------------------------------
# Une combinaison
# --------------------------------------------------------------------------
def _run_cell(mode, strat, p, seeds, n_clients, n_rounds, local_epochs, alpha,
              eval_every=None):
    """
    Execute une combinaison (mode, strategie, taux) sur toutes les graines.

    Retourne les metriques agregees ainsi que deux indicateurs propres a H3 :
    la part des rounds sans aucun participant, et un controle de non-divergence
    fonde sur l'evolution du F1-score entre les points de controle.
    """
    # au moins trois points de controle, pour que la non-divergence soit
    # observable sur l'evolution du F1 et non sur une mesure unique
    eval_every = eval_every or max(1, n_rounds // 3)
    results, vides, converge = [], [], []

    for seed in seeds:
        clients = pv2.build_federated_dataset_v2(
            n_clients=n_clients, iid=False, seed=seed, alpha=alpha)

        gm, hist = fed.train_federated(
            clients, "dense_ae", strat,
            n_rounds=n_rounds, local_epochs=local_epochs,
            disconnect_rate=p, disconnect_mode=mode,
            seed=seed, eval_every=eval_every, verbose=False)

        results.append(pv2.evaluate_v2(gm, clients))

        # rounds pendant lesquels aucun noeud n'etait disponible
        n_vides = sum(1 for h in hist if h.get("n_participants", 1) == 0)
        vides.append(n_vides / max(1, n_rounds))

        # non-divergence : le F1 au dernier point de controle ne doit pas
        # s'effondrer par rapport au meilleur point atteint
        f1s = [h["f1"] for h in hist
               if "f1" in h and not np.isnan(h.get("f1", np.nan))]
        if len(f1s) >= 2 and max(f1s) > 1e-6:
            converge.append(f1s[-1] >= 0.5 * max(f1s))
        else:
            converge.append(len(f1s) > 0)

    agg = metrics_mod.aggregate_seeds(results)
    agg.update({
        "mode_deconnexion": mode,
        "strategie": strat,
        "taux_p": p,
        "auc_par_client_moy": round(float(np.mean(
            [r["auc_moy_par_client"] for r in results])), 4),
        "f1_par_client_moy": round(float(np.mean(
            [r["f1_moy_par_client"] for r in results])), 4),
        "part_rounds_sans_participant": round(float(np.mean(vides)), 3),
        "non_divergence": bool(all(converge)),
    })
    return agg


# --------------------------------------------------------------------------
# Campagne
# --------------------------------------------------------------------------
def run_h3_v2(quick=False, alpha=ALPHA, resume=False):
    seeds = [0] if quick else SEEDS_V3
    n_clients = 5 if quick else config.N_CLIENTS
    n_rounds = 5 if quick else ROUNDS_V3
    local_epochs = 1 if quick else config.LOCAL_EPOCHS
    rates = [0.0, 0.4] if quick else RATES_V3
    modes = ["independent"] if quick else MODES_V3

    os.makedirs(RESULTS_DIR, exist_ok=True)

    deja = set()
    rows = []
    if resume and os.path.exists(OUT_CSV):
        prev = pd.read_csv(OUT_CSV)
        rows = prev.to_dict("records")
        deja = {(r["mode_deconnexion"], r["strategie"], float(r["taux_p"]))
                for r in rows}
        print(f"  reprise : {len(deja)} combinaisons deja presentes")

    total = len(modes) * len(STRATS_V3) * len(rates)
    fait = 0
    t_debut = time.time()

    for mode in modes:
        for strat in STRATS_V3:
            for p in rates:
                fait += 1
                if (mode, strat, float(p)) in deja:
                    print(f"  [{fait}/{total}] {mode}/{strat} p={p} deja fait")
                    continue

                t0 = time.time()
                agg = _run_cell(mode, strat, p, seeds, n_clients,
                                n_rounds, local_epochs, alpha)
                rows.append(agg)

                # ecriture apres chaque combinaison : une interruption ne fait
                # perdre que la combinaison en cours
                pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

                dt = time.time() - t0
                reste = (total - fait) * (time.time() - t_debut) / max(1, fait)
                print(f"  [{fait}/{total}] {mode}/{strat} p={p} : "
                      f"F1={agg.get('f1_moy')} AUC={agg.get('auc_par_client_moy')} "
                      f"({dt:.0f}s, reste environ {reste/3600:.1f}h)", flush=True)

    df = pd.DataFrame(rows)
    print(f"\n>>> {OUT_CSV}")
    cols = ["mode_deconnexion", "strategie", "taux_p", "f1_moy", "f1_ect",
            "rappel_moy", "auc_par_client_moy",
            "part_rounds_sans_participant", "non_divergence"]
    cols = [c for c in cols if c in df.columns]
    print(df[cols].to_string(index=False))

    _verdict(df)
    return df


def _verdict(df):
    """Confronte les resultats aux criteres de III.4.4."""
    print("\n--- H3 ---")
    if "f1_moy" not in df.columns:
        return
    for mode in df["mode_deconnexion"].unique():
        for strat in df["strategie"].unique():
            sub = df[(df["mode_deconnexion"] == mode)
                     & (df["strategie"] == strat)].sort_values("taux_p")
            if len(sub) < 2:
                continue
            f0 = float(sub.iloc[0]["f1_moy"])
            fmax = float(sub.iloc[-1]["f1_moy"])
            pmax = float(sub.iloc[-1]["taux_p"])
            div = "oui" if bool(sub["non_divergence"].all()) else "NON"
            print(f"  {mode:12s} {strat:8s} : F1 {f0:.4f} (p=0) -> {fmax:.4f} "
                  f"(p={pmax}) soit {(fmax-f0)*100:+5.1f} pts | "
                  f"convergence maintenue : {div}")

    print("\n  Criteres (III.4.4) : convergence maintenue jusqu'a p=0,5 ;")
    print("  degradation du F1 entre p=0 et p=0,5 inferieure a 10 points ;")
    print("  absence de divergence du modele global.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="execution de verification, resultats non publiables")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--resume", action="store_true",
                    help="reprend la campagne en sautant les combinaisons faites")
    args = ap.parse_args()

    data_mod.download_nab(config.SERIES_WITH_ANOMALIES
                          + config.SERIES_NO_ANOMALY)
    run_h3_v2(quick=args.quick, alpha=args.alpha, resume=args.resume)
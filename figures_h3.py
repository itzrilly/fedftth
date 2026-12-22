"""
Figures de la campagne H3 : performance de detection sous deconnexions.

Deux figures sont produites.

La premiere trace le F1-score en fonction du taux d'indisponibilite, pour les
quatre combinaisons de mode et de strategie. La couleur distingue FedAvg de
FedProx, dont la comparaison est l'objet principal ; le style de trait
distingue le mode independant du mode par rafales.

La seconde trace la degradation relative au regime sans deconnexion. Ramener
les quatre series a une origine commune rend directement lisible l'ecart
entre strategies, que les niveaux absolus masquent.

Le seuil de validation de dix points n'est pas represente : toutes les valeurs
en sont tres eloignees, et le faire figurer comprimerait l'echelle au point de
rendre les courbes indistinctes. Il est rapporte dans le texte.

Usage :
    python figures_h3.py
    python figures_h3.py --csv results/tableau_h3_v2.csv --out figures
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COULEURS = {"fedavg": "#1F4E79", "fedprox": "#C0504D"}
STYLES = {"independent": "-", "burst": "--"}
MARQUEURS = {"independent": "o", "burst": "s"}
NOMS_MODE = {"independent": "indépendant", "burst": "rafales"}
NOMS_STRAT = {"fedavg": "FedAvg", "fedprox": "FedProx"}

# leger decalage horizontal par serie, pour que les barres d'erreur
# ne se superposent pas aux memes abscisses
DECALAGE = {("independent", "fedavg"): -0.0135,
            ("independent", "fedprox"): -0.0045,
            ("burst", "fedavg"): 0.0045,
            ("burst", "fedprox"): 0.0135}

SERIES = [("independent", "fedavg"), ("independent", "fedprox"),
          ("burst", "fedavg"), ("burst", "fedprox")]


def _style_axes(ax):
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    for cote in ("left", "bottom"):
        ax.spines[cote].set_linewidth(0.8)
        ax.spines[cote].set_color("#5F5E5A")
    ax.grid(axis="y", linestyle=":", linewidth=0.6, color="#B4B2A9", alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9, length=3, width=0.8, colors="#444441")


def _serie(df, mode, strat):
    s = df[(df["mode_deconnexion"] == mode)
           & (df["strategie"] == strat)].sort_values("taux_p")
    if s.empty:
        return None
    x = s["taux_p"].to_numpy(dtype=float)
    y = s["f1_moy"].to_numpy(dtype=float)
    e = (s["f1_ect"].to_numpy(dtype=float) if "f1_ect" in s
         else np.zeros(len(x)))
    return x, y, e


def _enregistrer(fig, out_dir, nom):
    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, f"{nom}.png")
    fig.savefig(png, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(out_dir, f"{nom}.pdf"), bbox_inches="tight")
    plt.close(fig)
    return png


def figure_f1(df, out_dir, nom="figure_h3_f1_vs_p"):
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=300)

    for mode, strat in SERIES:
        d = _serie(df, mode, strat)
        if d is None:
            continue
        x, y, e = d
        xd = x + DECALAGE[(mode, strat)]
        ax.errorbar(xd, y, yerr=e, fmt="none", ecolor=COULEURS[strat],
                    elinewidth=0.9, capsize=2.5, capthick=0.9, alpha=0.65)
        ax.plot(xd, y, STYLES[mode], color=COULEURS[strat],
                marker=MARQUEURS[mode], markersize=5.5, linewidth=1.7,
                markerfacecolor="white", markeredgewidth=1.5,
                label=f"{NOMS_STRAT[strat]}, {NOMS_MODE[mode]}")

    ax.set_xlabel("Taux d'indisponibilité des nœuds $p$", fontsize=10,
                  color="#2C2C2A")
    ax.set_ylabel("F1-score", fontsize=10, color="#2C2C2A")
    ax.set_xticks(sorted(df["taux_p"].unique()))
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower center",
              bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=2.0,
              handlelength=2.6, labelcolor="#2C2C2A")
    ax.set_xlim(-0.03, max(df["taux_p"]) + 0.03)
    return _enregistrer(fig, out_dir, nom)


def figure_degradation(df, out_dir, nom="figure_h3_degradation"):
    """Ecart au regime sans deconnexion, en points de F1-score."""
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=300)

    for mode, strat in SERIES:
        d = _serie(df, mode, strat)
        if d is None:
            continue
        x, y, e = d
        base = y[np.argmin(x)]
        delta = (y - base) * 100
        # le point de reference vaut zero par construction : il ne porte pas
        # d'incertitude propre. Les barres des autres points reportent la
        # dispersion de la mesure a ce taux, non celle de la difference.
        err = e * 100
        err[np.argmin(x)] = 0.0
        xd = x + DECALAGE[(mode, strat)]
        ax.errorbar(xd, delta, yerr=err, fmt="none",
                    ecolor=COULEURS[strat], elinewidth=0.9, capsize=2.5,
                    capthick=0.9, alpha=0.65)
        ax.plot(xd, delta, STYLES[mode], color=COULEURS[strat],
                marker=MARQUEURS[mode], markersize=5.5, linewidth=1.7,
                markerfacecolor="white", markeredgewidth=1.5,
                label=f"{NOMS_STRAT[strat]}, {NOMS_MODE[mode]}")

    ax.axhline(0, color="#5F5E5A", linewidth=0.9)
    ax.set_xlabel("Taux d'indisponibilité des nœuds $p$", fontsize=10,
                  color="#2C2C2A")
    ax.set_ylabel("Écart au régime sans déconnexion\n(points de F1-score)",
                  fontsize=10, color="#2C2C2A")
    ax.set_xticks(sorted(df["taux_p"].unique()))
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower center",
              bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=2.0,
              handlelength=2.6, labelcolor="#2C2C2A")
    ax.set_xlim(-0.03, max(df["taux_p"]) + 0.03)
    return _enregistrer(fig, out_dir, nom)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/tableau_h3_v2.csv")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    manquantes = ({"mode_deconnexion", "strategie", "taux_p", "f1_moy"}
                  - set(df.columns))
    if manquantes:
        raise SystemExit(f"colonnes absentes du fichier : {sorted(manquantes)}")

    for chemin in (figure_f1(df, args.out), figure_degradation(df, args.out)):
        print(f">>> {chemin}  (et la version PDF)")


if __name__ == "__main__":
    main()
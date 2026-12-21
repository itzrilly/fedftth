"""
Metriques d'evaluation (III.4).

Trois familles : qualite de detection, detection precoce, couts.
"""
import numpy as np
from sklearn.metrics import (precision_recall_fscore_support, roc_auc_score,
                             confusion_matrix)

import config


# --------------------------------------------------------------------------
# Seuil de detection
# --------------------------------------------------------------------------
def select_threshold(scores_val, y_val=None,
                     percentile=config.THRESHOLD_PERCENTILE):
    """
    Determine le seuil tau (II.1.1) comme un percentile des scores observes
    sur la validation.

    Si y_val est fourni, seules les fenetres normales servent a l'estimation,
    ce qui correspond a la logique semi-supervisee : le seuil delimite le
    comportement normal appris, il n'est pas optimise sur les anomalies.
    """
    if len(scores_val) == 0:
        return np.inf
    s = scores_val if y_val is None else scores_val[y_val == 0]
    if len(s) == 0:
        s = scores_val
    return float(np.percentile(s, percentile))


# --------------------------------------------------------------------------
# Qualite de detection
# --------------------------------------------------------------------------
def classification_metrics(y_true, scores, threshold):
    """
    Precision, rappel, F1 et AUC-ROC (III.4.1).

    L'exactitude globale n'est pas rapportee : dans un probleme aussi
    desequilibre, un detecteur muet l'optimiserait.
    """
    y_pred = (scores > threshold).astype(np.int8)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)

    try:
        auc = roc_auc_score(y_true, scores) if len(np.unique(y_true)) > 1 else float("nan")
    except ValueError:
        auc = float("nan")

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "precision": float(prec),
        "rappel": float(rec),
        "f1": float(f1),
        "auc_roc": float(auc),
        "taux_faux_positifs": float(fpr),
        "vp": int(tp), "fp": int(fp), "fn": int(fn), "vn": int(tn),
    }


# --------------------------------------------------------------------------
# Detection precoce
# --------------------------------------------------------------------------
def detection_delay(y_true, scores, threshold, end_idx):
    """
    Delai de detection (III.4.2).

    Pour chaque episode d'anomalie contigu, mesure l'ecart en nombre de
    fenetres entre la premiere alerte emise a l'interieur de l'episode et
    le debut de cet episode. Un delai faible traduit une detection precoce.

    Retourne le delai moyen, le nombre d'episodes et le nombre d'episodes
    detectes.
    """
    y_pred = (scores > threshold).astype(np.int8)
    episodes = _contiguous_episodes(y_true)
    if not episodes:
        return {"delai_moyen": float("nan"), "episodes": 0, "episodes_detectes": 0,
                "taux_detection_episodes": float("nan")}

    delays = []
    detected = 0
    for start, end in episodes:
        hits = np.where(y_pred[start:end + 1] == 1)[0]
        if len(hits):
            detected += 1
            delays.append(int(hits[0]))

    return {
        "delai_moyen": float(np.mean(delays)) if delays else float("nan"),
        "episodes": len(episodes),
        "episodes_detectes": detected,
        "taux_detection_episodes": detected / len(episodes),
    }


def _contiguous_episodes(y):
    """Bornes [debut, fin] de chaque sequence contigue d'etiquettes 1."""
    y = np.asarray(y)
    if len(y) == 0:
        return []
    d = np.diff(np.concatenate([[0], (y == 1).astype(np.int8), [0]]))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def nab_like_score(y_true, scores, threshold,
                   w_tp=1.0, w_fp=-0.11, w_fn=-1.0):
    """
    Score inspire du systeme de notation NAB (III.4.2).

    Une detection situee tot dans la fenetre d'anomalie est davantage
    recompensee qu'une detection tardive ; les fausses alertes sont penalisees.

    ATTENTION memoire : il s'agit d'une reimplementation simplifiee de la
    logique NAB, suffisante pour comparer les configurations entre elles.
    Pour une comparaison avec les resultats publies sur le benchmark, utiliser
    le scorer officiel du depot numenta/NAB plutot que cette fonction, et le
    preciser explicitement dans le chapitre IV.
    """
    y_pred = (scores > threshold).astype(np.int8)
    episodes = _contiguous_episodes(y_true)
    total = 0.0

    covered = np.zeros(len(y_true), dtype=bool)
    for start, end in episodes:
        covered[start:end + 1] = True
        length = max(1, end - start + 1)
        hits = np.where(y_pred[start:end + 1] == 1)[0]
        if len(hits):
            # position relative de la premiere detection : 0 = debut
            rel = hits[0] / length
            total += w_tp * (2.0 / (1.0 + np.exp(5.0 * rel)))
        else:
            total += w_fn

    n_fp = int(((y_pred == 1) & (~covered)).sum())
    total += w_fp * n_fp

    # normalisation : score parfait = un vrai positif immediat par episode
    best = w_tp * len(episodes) if episodes else 1.0
    return {"score_nab_brut": float(total),
            "score_nab_normalise": float(total / best) if best else float("nan"),
            "faux_positifs_hors_episode": n_fp}


# --------------------------------------------------------------------------
# Couts
# --------------------------------------------------------------------------
def communication_volume(n_params, n_rounds, n_clients,
                         bytes_per_param=4, both_ways=True):
    """
    Volume de communication cumule (II.4.3 et III.4.3), en octets.

    2 * |w| * p par round et par noeud, le facteur 2 rendant compte de la
    descente et de la remontee.
    """
    factor = 2 if both_ways else 1
    per_round_per_client = factor * n_params * bytes_per_param
    return {
        "octets_par_round_par_noeud": int(per_round_per_client),
        "ko_par_round_par_noeud": round(per_round_per_client / 1024, 2),
        "total_mo": round(per_round_per_client * n_rounds * n_clients / (1024 ** 2), 3),
    }


def centralized_volume(n_points, n_clients, bytes_per_point=16):
    """
    Volume qu'impliquerait la remontee centralisee des donnees brutes,
    pour comparaison (II.4.3).

    bytes_per_point : horodatage + valeur en representation compacte.
    """
    total = n_points * n_clients * bytes_per_point
    return {"total_mo": round(total / (1024 ** 2), 3)}


def rounds_to_converge(history, target_frac=0.95, key="f1"):
    """
    Nombre de rounds pour atteindre target_frac de la performance finale
    (III.4.3). Metrique pertinente car chaque round consomme de la bande
    passante.
    """
    vals = [h[key] for h in history if not np.isnan(h.get(key, np.nan))]
    if not vals:
        return float("nan")
    final = vals[-1]
    if final <= 0:
        return float("nan")
    for i, v in enumerate(vals):
        if v >= target_frac * final:
            return i + 1
    return len(vals)


# --------------------------------------------------------------------------
# Agregation multi-graines
# --------------------------------------------------------------------------
def aggregate_seeds(results, keys=("f1", "precision", "rappel", "auc_roc")):
    """
    Moyenne et ecart-type sur les graines (III.3.5).

    Cette agregation est indispensable : sur dix noeuds, la variance entre
    executions peut depasser l'ecart entre deux methodes.
    """
    out = {}
    for k in keys:
        vals = [r[k] for r in results if k in r and not np.isnan(r[k])]
        if vals:
            out[f"{k}_moy"] = round(float(np.mean(vals)), 4)
            out[f"{k}_ect"] = round(float(np.std(vals)), 4)
    out["n_graines"] = len(results)
    return out

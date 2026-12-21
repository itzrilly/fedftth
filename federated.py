"""
Protocole de federation et simulation des deconnexions (II.4, III.3.3).

Implemente FedAvg et FedProx, ainsi que les deux modeles d'indisponibilite
des noeuds : independante et par rafales.
"""
import numpy as np

import config
import data as data_mod
import metrics as metrics_mod
import models as models_mod


# --------------------------------------------------------------------------
# Agregation
# --------------------------------------------------------------------------
def fedavg(weights_list, sizes):
    """
    Moyenne ponderee par la taille des jeux de donnees locaux (II.4.1) :
        w(t+1) = somme_k (n_k / n_S) * w_k(t+1)

    La ponderation evite qu'un noeud disposant de peu de donnees n'influence
    excessivement le modele global lorsqu'il est l'un des rares participants
    d'un round (II.4.2).
    """
    if not weights_list:
        return None
    total = float(sum(sizes))
    if total == 0:
        return weights_list[0]
    coeffs = [s / total for s in sizes]
    return [
        sum(c * np.asarray(w[layer]) for c, w in zip(coeffs, weights_list))
        for layer in range(len(weights_list[0]))
    ]


def aggregate_forests(estimator_lists, max_trees=config.IFOREST_N_ESTIMATORS):
    """
    Agregation d'ensembles pour l'Isolation Forest (II.3.3).

    Chaque noeud contribue un sous-ensemble de ses arbres au modele global.
    Ce n'est pas une moyenne de parametres : la structure d'un arbre ne se
    moyenne pas. Cette difference de nature constitue une limite de
    comparabilite avec les autoencodeurs.
    """
    if not estimator_lists:
        return []
    n_clients = len(estimator_lists)
    per_client = max(1, max_trees // n_clients)
    pooled = []
    for est in estimator_lists:
        pooled.extend(list(est)[:per_client])
    return pooled[:max_trees]


# --------------------------------------------------------------------------
# Disponibilite des noeuds
# --------------------------------------------------------------------------
class AvailabilitySimulator:
    """
    Simulation de l'indisponibilite intermittente (III.3.3).

    mode="independent" : a chaque round, chaque noeud est indisponible avec
        une probabilite p, independamment des autres et des rounds precedents.
    mode="burst" : un noeud declare indisponible le reste pendant un nombre
        de rounds tire aleatoirement. Reproduit une coupure electrique
        prolongee, regime plus defavorable.
    """

    def __init__(self, n_clients, p, mode="independent", seed=0):
        self.n = n_clients
        self.p = p
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self._blocked_until = np.zeros(n_clients, dtype=int)

    def available(self, round_idx):
        if self.p <= 0:
            return list(range(self.n))

        if self.mode == "independent":
            draw = self.rng.random(self.n)
            return [k for k in range(self.n) if draw[k] >= self.p]

        # mode rafales
        avail = []
        for k in range(self.n):
            if round_idx < self._blocked_until[k]:
                continue
            if self.rng.random() < self.p:
                dur = self.rng.integers(config.BURST_MIN_ROUNDS,
                                        config.BURST_MAX_ROUNDS + 1)
                self._blocked_until[k] = round_idx + dur
                continue
            avail.append(k)
        return avail


# --------------------------------------------------------------------------
# Boucle de federation
# --------------------------------------------------------------------------
def train_federated(clients, model_name="dense_ae", strategy="fedavg",
                    n_rounds=config.N_ROUNDS,
                    local_epochs=config.LOCAL_EPOCHS,
                    batch_size=config.BATCH_SIZE,
                    client_fraction=config.CLIENT_FRACTION,
                    disconnect_rate=0.0, disconnect_mode="independent",
                    seed=0, eval_every=5, verbose=True):
    """
    Execute le protocole de federation decrit en II.4.1.

    strategy : "fedavg" ou "fedprox"
    Retourne (modele_global, historique).
    """
    rng = np.random.default_rng(seed)
    n_clients = len(clients)

    global_model = models_mod.build_model(model_name, seed=seed)
    is_param = global_model.is_parametric

    # jeux d'entrainement locaux, filtres en semi-supervise
    local_train = [data_mod.normal_only(c["train"][0], c["train"][1])
                   for c in clients]
    sizes = [len(x) for x in local_train]

    availability = AvailabilitySimulator(n_clients, disconnect_rate,
                                         mode=disconnect_mode, seed=seed)
    history = []
    local_models = {}

    for r in range(n_rounds):
        # 1. determination des noeuds disponibles, puis selection d'une fraction C
        avail = availability.available(r)
        if not avail:
            history.append({"round": r + 1, "n_participants": 0,
                            "note": "aucun noeud disponible"})
            continue
        n_sel = max(1, int(round(client_fraction * len(avail))))
        selected = sorted(rng.choice(avail, size=n_sel, replace=False).tolist())

        gw = global_model.get_weights()
        updates, update_sizes = [], []

        for k in selected:
            if sizes[k] == 0:
                continue
            # 2-3. distribution du modele global puis entrainement local
            if k not in local_models:
                local_models[k] = models_mod.build_model(model_name, seed=seed)
            lm = local_models[k]
            lm.set_weights(gw)

            if is_param and strategy == "fedprox":
                lm.fit_proximal(local_train[k], gw, mu=config.MU_FEDPROX,
                                epochs=local_epochs, batch_size=batch_size)
            else:
                lm.fit(local_train[k], epochs=local_epochs,
                       batch_size=batch_size, verbose=0)

            # 4. remontee des parametres
            updates.append(lm.get_weights())
            update_sizes.append(sizes[k])

        # 5. agregation
        if updates:
            if is_param:
                global_model.set_weights(fedavg(updates, update_sizes))
            else:
                global_model.set_weights(aggregate_forests(updates))

        if (r + 1) % eval_every == 0 or r == n_rounds - 1:
            ev = evaluate_global(global_model, clients)
            ev.update({"round": r + 1, "n_participants": len(updates)})
            history.append(ev)
            if verbose:
                print(f"    round {r+1:3d}/{n_rounds}  "
                      f"noeuds={len(updates):2d}  F1={ev['f1']:.3f}  "
                      f"AUC={ev['auc_roc']:.3f}")

    return global_model, history


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def evaluate_global(model, clients):
    """
    Evalue le modele global sur l'union des jeux de test locaux.

    Le seuil tau est determine sur la validation de chaque noeud puis
    applique a son propre test, ce qui reflete un calibrage local :
    en deploiement, chaque noeud calibre son seuil sur ses propres donnees.
    """
    y_all, pred_scores, thresholds = [], [], []
    for c in clients:
        Xva, yva, _ = c["val"]
        Xte, yte, _ = c["test"]
        if len(Xte) == 0:
            continue
        s_va = model.score(Xva)
        tau = metrics_mod.select_threshold(s_va, yva)
        s_te = model.score(Xte)
        # score centre sur le seuil local : permet une evaluation agregee
        pred_scores.append(s_te - tau)
        y_all.append(yte)
        thresholds.append(tau)

    if not y_all:
        return {"f1": float("nan"), "auc_roc": float("nan")}

    y_true = np.concatenate(y_all)
    scores = np.concatenate(pred_scores)
    res = metrics_mod.classification_metrics(y_true, scores, threshold=0.0)
    res["seuil_moyen"] = float(np.mean(thresholds))
    return res


def evaluate_detailed(model, clients, label=""):
    """Evaluation complete : classification, delai, score NAB, pour le ch. IV."""
    y_all, pred_scores = [], []
    for c in clients:
        Xva, yva, _ = c["val"]
        Xte, yte, _ = c["test"]
        if len(Xte) == 0:
            continue
        tau = metrics_mod.select_threshold(model.score(Xva), yva)
        pred_scores.append(model.score(Xte) - tau)
        y_all.append(yte)

    y_true = np.concatenate(y_all)
    scores = np.concatenate(pred_scores)

    res = {"configuration": label}
    res.update(metrics_mod.classification_metrics(y_true, scores, 0.0))
    res.update(metrics_mod.detection_delay(y_true, scores, 0.0, None))
    res.update(metrics_mod.nab_like_score(y_true, scores, 0.0))
    return res


# --------------------------------------------------------------------------
# Configurations de reference
# --------------------------------------------------------------------------
def train_centralized(clients, model_name="dense_ae", seed=0,
                      epochs=None, batch_size=config.BATCH_SIZE):
    """
    Configuration centralisee (III.3.4) : un modele unique entraine sur
    l'agregation de toutes les donnees.

    Viole l'hypothese de non-centralisation et ne correspond a aucun
    deploiement envisageable ; sert de borne superieure de performance.
    """
    epochs = epochs or (config.N_ROUNDS * config.LOCAL_EPOCHS // 10)
    X = np.concatenate([data_mod.normal_only(c["train"][0], c["train"][1])
                        for c in clients])
    model = models_mod.build_model(model_name, seed=seed)
    model.fit(X, epochs=epochs, batch_size=batch_size, verbose=0)
    return model


def train_local_only(clients, model_name="dense_ae", seed=0,
                     epochs=None, batch_size=config.BATCH_SIZE):
    """
    Configuration purement locale (III.3.4) : chaque noeud entraine son
    propre modele sans aucun echange. Respecte toutes les contraintes mais
    ne beneficie d'aucun apprentissage collectif ; borne inferieure.

    Retourne la liste des modeles locaux.
    """
    epochs = epochs or (config.N_ROUNDS * config.LOCAL_EPOCHS // 10)
    out = []
    for c in clients:
        X = data_mod.normal_only(c["train"][0], c["train"][1])
        m = models_mod.build_model(model_name, seed=seed)
        m.fit(X, epochs=epochs, batch_size=batch_size, verbose=0)
        out.append(m)
    return out


def evaluate_local_models(local_models, clients):
    """Evalue chaque modele local sur son propre test, puis agrege."""
    y_all, pred_scores = [], []
    for m, c in zip(local_models, clients):
        Xva, yva, _ = c["val"]
        Xte, yte, _ = c["test"]
        if len(Xte) == 0:
            continue
        tau = metrics_mod.select_threshold(m.score(Xva), yva)
        pred_scores.append(m.score(Xte) - tau)
        y_all.append(yte)
    if not y_all:
        return {"f1": float("nan")}
    return metrics_mod.classification_metrics(
        np.concatenate(y_all), np.concatenate(pred_scores), 0.0)

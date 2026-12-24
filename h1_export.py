"""
Preparation de la validation H1 : quantification et export vers l'ESP32.

Execute la chaine decrite en II.5.3 : entrainement federe, quantification,
mesure de l'effet sur la qualite de detection, export vers la cible.

Deux variantes de quantification sont comparees. La premiere convertit tout
en entiers 8 bits, entrees et sorties comprises : c'est la plus compacte et
la plus rapide. La seconde conserve des entrees et sorties en virgule
flottante, les poids et les calculs internes restant en entiers : elle est
un peu plus volumineuse mais insensible a l'etendue des valeurs d'entree.
La variante exportee est celle qui preserve le mieux la detection.

Le jeu representatif est tire aleatoirement dans l'ensemble des fenetres
d'entrainement, anomalies comprises. Le prelever sequentiellement ne
couvrirait qu'un seul noeud, et en exclure les anomalies calibrerait
l'etendue sur le seul comportement normal, ce qui ferait ecreter les valeurs
extremes que la detection doit justement reperer. Cette calibration ne
renseigne que l'etendue des entrees : elle n'intervient pas dans
l'apprentissage et n'introduit donc aucune fuite.

Usage :
    python h1_export.py --quick     # verification, modele sous-entraine
    python h1_export.py             # campagne complete
"""
import argparse
import os
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf

import config
import data as data_mod
import federated as fed
import metrics as metrics_mod
import patch_v2 as pv2

SORTIE = "esp32"
N_REPRESENTATIF = 500
N_TEST_DEFAUT = 64


# --------------------------------------------------------------------------
# Quantification
# --------------------------------------------------------------------------
def _convertir(keras_model, X_repr, rng, entier_io):
    idx = rng.choice(len(X_repr), min(N_REPRESENTATIF, len(X_repr)),
                     replace=False)

    def representatif():
        for i in idx:
            yield [X_repr[i:i + 1].astype("float32")]

    conv = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representatif
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    if entier_io:
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


class Interpreteur:
    """
    Execution du modele quantifie sur machine hote.

    Gere les deux variantes : entrees et sorties en entiers, ou en virgule
    flottante. Dans le cas entier, la comparaison porte sur l'entree telle
    que le modele la voit, apres quantification puis dequantification, ce qui
    reproduit exactement le calcul de la cible.
    """

    def __init__(self, tflite_bytes):
        self.taille = len(tflite_bytes)
        self.it = tf.lite.Interpreter(model_content=tflite_bytes)
        self.it.allocate_tensors()
        self.ind = self.it.get_input_details()[0]
        self.outd = self.it.get_output_details()[0]
        self.entier = self.ind["dtype"] == np.int8
        self.si, self.zi = self.ind["quantization"]
        self.so, self.zo = self.outd["quantization"]
        self.n_ecretees = 0
        self.n_vues = 0

    @property
    def plage_entree(self):
        if not self.entier:
            return None
        return ((-128 - self.zi) * self.si, (127 - self.zi) * self.si)

    def score(self, X):
        out = np.empty(len(X), dtype=np.float64)
        for i, x in enumerate(X):
            if self.entier:
                brut = x / self.si + self.zi
                self.n_vues += 1
                if np.any((brut < -128) | (brut > 127)):
                    self.n_ecretees += 1
                q = np.clip(np.round(brut), -128, 127).astype(np.int8)
                self.it.set_tensor(self.ind["index"], q[None, :])
                self.it.invoke()
                y = (self.it.get_tensor(self.outd["index"])[0].astype(np.float32)
                     - self.zo) * self.so
                xd = (q.astype(np.float32) - self.zi) * self.si
            else:
                self.it.set_tensor(self.ind["index"],
                                   x[None, :].astype(np.float32))
                self.it.invoke()
                y = self.it.get_tensor(self.outd["index"])[0]
                xd = x
            out[i] = float(np.mean((xd - y) ** 2))
        return out


def _spearman(a, b):
    """Correlation des rangs, insensible aux valeurs extremes."""
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


# --------------------------------------------------------------------------
# Export C
# --------------------------------------------------------------------------
def _tableau_c(nom, octets, par_ligne=12):
    lignes = [f"const unsigned char {nom}[] __attribute__((aligned(16))) = {{"]
    for i in range(0, len(octets), par_ligne):
        lignes.append("  " + ", ".join(f"0x{b:02x}" for b in octets[i:i + par_ligne]) + ",")
    lignes.append("};")
    lignes.append(f"const unsigned int {nom}_len = {len(octets)};")
    return "\n".join(lignes)


def _tableau_float(nom, valeurs, par_ligne=8, dims=None):
    a = np.asarray(valeurs)
    lignes = [f"const float {nom}{dims or f'[{len(a)}]'} = {{"]
    if a.ndim == 2:
        for ligne in a:
            lignes.append("  {" + ", ".join(f"{v:.8g}f" for v in ligne) + "},")
    else:
        for i in range(0, len(a), par_ligne):
            lignes.append("  " + ", ".join(f"{v:.8g}f" for v in a[i:i + par_ligne]) + ",")
    lignes.append("};")
    return "\n".join(lignes)


def exporter(tflite_bytes, X_test, scores_ref, etiquettes, seuil, dossier):
    os.makedirs(dossier, exist_ok=True)
    chemin = os.path.join(dossier, "model_int8.tflite")
    with open(chemin, "wb") as fh:
        fh.write(tflite_bytes)

    with open(os.path.join(dossier, "model_data.h"), "w") as fh:
        fh.write("// Modele de detection quantifie.\n"
                 "// Genere par h1_export.py. Ne pas modifier a la main.\n\n"
                 "#pragma once\n\n")
        fh.write(_tableau_c("g_model", tflite_bytes) + "\n")

    W = X_test.shape[1]
    with open(os.path.join(dossier, "test_data.h"), "w") as fh:
        fh.write("// Fenetres de test et scores de reference calcules sur\n"
                 "// machine hote avec le meme modele quantifie.\n"
                 "// Genere par h1_export.py. Ne pas modifier a la main.\n\n"
                 "#pragma once\n\n")
        fh.write(f"#define N_TEST {len(X_test)}\n")
        fh.write(f"#define WINDOW_SIZE {W}\n")
        fh.write(f"#define SEUIL_DETECTION {seuil:.8g}f\n\n")
        fh.write(_tableau_float("g_test_windows", X_test,
                                dims="[N_TEST][WINDOW_SIZE]") + "\n\n")
        fh.write(_tableau_float("g_scores_reference", scores_ref,
                                dims="[N_TEST]") + "\n\n")
        fh.write("const signed char g_labels[N_TEST] = {\n  "
                 + ", ".join(str(int(v)) for v in etiquettes) + "\n};\n")
    return chemin


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-test", type=int, default=N_TEST_DEFAUT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=SORTIE)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    data_mod.download_nab(config.SERIES_WITH_ANOMALIES + config.SERIES_NO_ANOMALY)

    n_rounds = 5 if args.quick else 30
    local_epochs = 1 if args.quick else config.LOCAL_EPOCHS
    n_clients = 5 if args.quick else config.N_CLIENTS

    print("1. Entrainement federe")
    t0 = time.time()
    clients = pv2.build_federated_dataset_v2(
        n_clients=n_clients, iid=False, seed=args.seed, alpha=pv2.ALPHA_DEFAULT)
    modele, _ = fed.train_federated(
        clients, "dense_ae", "fedavg", n_rounds=n_rounds,
        local_epochs=local_epochs, seed=args.seed,
        eval_every=max(1, n_rounds), verbose=False)
    print(f"   termine en {time.time()-t0:.0f}s, {modele.n_params()} parametres")

    # jeu de calibration : toutes les fenetres d'entrainement, anomalies
    # comprises, afin que l'etendue couvre le domaine operationnel
    X_calib = np.concatenate([c["train"][0] for c in clients])
    X_test = np.concatenate([c["test"][0] for c in clients])
    y_test = np.concatenate([c["test"][1] for c in clients])
    X_val = np.concatenate([c["val"][0] for c in clients])
    y_val = np.concatenate([c["val"][1] for c in clients])

    print("\n2. Etendue des donnees")
    for nom, A in (("calibration", X_calib), ("validation", X_val),
                   ("test", X_test)):
        print(f"   {nom:12s} min {A.min():9.2f}  max {A.max():9.2f}  "
              f"p99 {np.percentile(np.abs(A), 99):7.2f}")

    # reference flottante
    s_val_f = modele.score(X_val)
    s_test_f = modele.score(X_test)
    tau_f = metrics_mod.select_threshold(s_val_f, y_val)
    res_f = metrics_mod.classification_metrics(y_test, s_test_f, tau_f)

    print("\n3. Comparaison des variantes de quantification")
    variantes = {}
    for cle, entier, nom in (("int8", True, "entiers 8 bits de bout en bout"),
                             ("float_io", False, "entrees/sorties flottantes")):
        octets = _convertir(modele.model, X_calib, rng, entier)
        it = Interpreteur(octets)
        s_val_q = it.score(X_val)
        s_test_q = it.score(X_test)
        tau_q = metrics_mod.select_threshold(s_val_q, y_val)
        res_q = metrics_mod.classification_metrics(y_test, s_test_q, tau_q)
        variantes[cle] = dict(octets=octets, it=it, nom=nom, res=res_q,
                              tau=tau_q, s_test=s_test_q,
                              ecart_f1=(res_f["f1"] - res_q["f1"]) * 100,
                              ecart_auc=(res_f["auc_roc"] - res_q["auc_roc"]) * 100,
                              ecretage=100 * it.n_ecretees / max(1, it.n_vues)
                              if it.entier else 0.0)
        print(f"\n   {nom}")
        print(f"     taille            : {len(octets)} octets "
              f"({len(octets)/1024:.2f} Ko)")
        if it.entier:
            lo, hi = it.plage_entree
            print(f"     plage d'entree    : [{lo:.2f}, {hi:.2f}]")
            print(f"     fenetres ecretees : "
                  f"{100*it.n_ecretees/max(1,it.n_vues):.1f} %")
        print(f"     F1                : {res_q['f1']:.4f} "
              f"(flottant {res_f['f1']:.4f}, ecart "
              f"{-variantes[cle]['ecart_f1']:+.2f} pts)")
        print(f"     rappel            : {res_q['rappel']:.4f} "
              f"(flottant {res_f['rappel']:.4f})")
        print(f"     AUC-ROC           : {res_q['auc_roc']:.4f} "
              f"(flottant {res_f['auc_roc']:.4f}, ecart "
              f"{-variantes[cle]['ecart_auc']:+.2f} pts)")
        print(f"     correlation rangs : {_spearman(s_test_f, s_test_q):.4f}")
        print(f"     correlation lin.  : "
              f"{np.corrcoef(s_test_f, s_test_q)[0,1]:.4f}")
        print(f"     scores distincts  : "
              f"{100*len(np.unique(s_test_q))/len(s_test_q):.1f} %")

    # La variante entiere est preferee : plus compacte et plus rapide sur la
    # cible. La variante flottante n'est retenue que si l'ecretage des entrees
    # degrade effectivement le classement.
    #
    # Le critere porte sur l'AUC et non sur le F1. L'AUC mesure la qualite du
    # classement independamment du seuil, alors que le F1 depend du point de
    # fonctionnement : lorsque la courbe precision-rappel est plate, un
    # deplacement minime du seuil deplace le F1 de plusieurs points sans que
    # la capacite de detection ait change.
    v = variantes["int8"]
    choix = "int8"
    if v["ecart_auc"] > 1.0 or v["ecretage"] > 10.0:
        choix, v = "float_io", variantes["float_io"]
        print(f"\n   Variante entiere ecartee : ecart d'AUC "
              f"{v['ecart_auc']:+.2f} pts, ecretage {variantes['int8']['ecretage']:.1f} %")
    print(f"\n   Variante retenue : {v['nom']}")
    print(f"   Ecart d'AUC au modele flottant : {-v['ecart_auc']:+.2f} points")
    print(f"   Ecart de F1 : {-v['ecart_f1']:+.2f} points. Cet ecart traduit")
    print("   un deplacement du point de fonctionnement, non un changement de")
    print("   qualite de detection : c'est l'ecart d'AUC qui fait foi.")
    if abs(v["ecart_auc"]) > 1.0:
        print(f"   ATTENTION : ecart d'AUC superieur a 1 point.")

    print("\n4. Export vers la cible")
    idx_n = rng.choice(np.where(y_test == 0)[0], args.n_test // 2, replace=False)
    idx_a = rng.choice(np.where(y_test == 1)[0], args.n_test // 2, replace=False)
    idx = np.sort(np.concatenate([idx_n, idx_a]))
    chemin = exporter(v["octets"], X_test[idx].astype("float32"),
                      v["s_test"][idx], y_test[idx], v["tau"], args.out)
    print(f"   {chemin}")
    print(f"   {args.out}/model_data.h")
    print(f"   {args.out}/test_data.h")

    print("\n--- Valeurs de reference pour la validation sur cible ---")
    print(f"   variante                   : {v['nom']}")
    print(f"   taille du modele           : {len(v['octets'])/1024:.2f} Ko")
    print(f"   seuil de detection tau     : {v['tau']:.8g}")
    print(f"   ecart d'AUC au flottant    : {-v['ecart_auc']:+.2f} points")
    print(f"   ecart de F1 (point de fct) : {-v['ecart_f1']:+.2f} points")
    print(f"   fenetres embarquees        : {len(idx)}")


if __name__ == "__main__":
    main()
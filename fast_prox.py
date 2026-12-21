"""
Acceleration de l'entrainement local FedProx.

L'implementation initiale de fit_proximal parcourt les lots dans une boucle
Python et evalue le gradient en mode eager. A chaque appel, TensorFlow
retrace la fonction de calcul, ce que signalent les avertissements
"tf.function retracing" observes en cours de campagne. Le surcout est tel que
FedProx s'execute environ douze fois plus lentement que FedAvg, portant la
campagne H3 a plus de vingt-six heures.

Ce module remplace fit_proximal par une version dont le pas d'optimisation
est compile une fois pour toutes et conserve sur l'instance du modele. Le
calcul effectue est strictement identique : meme perte, meme terme proximal,
meme optimiseur, meme nombre de pas. Seule la vitesse d'execution change.

Usage : ajouter en tete de patch_v3.py, avant les autres imports du projet,

    import fast_prox
    fast_prox.apply()

Un appel a apply() sans argument accelere les deux autoencodeurs.
"""
import numpy as np
import tensorflow as tf

import config
import models as models_mod


def _compiled_step(model, optimizer):
    """
    Compile le pas d'optimisation proximal pour un modele donne.

    reduce_retracing limite le nombre de versions compilees lorsque le dernier
    lot d'une epoque est incomplet : deux traces suffisent au lieu d'une par
    appel.
    """
    variables = model.trainable_variables

    @tf.function(reduce_retracing=True)
    def step(xb, gw, mu):
        with tf.GradientTape() as tape:
            recon = model(xb, training=True)
            loss = tf.reduce_mean(tf.square(xb - recon))
            prox = tf.add_n([tf.reduce_sum(tf.square(v - g))
                             for v, g in zip(variables, gw)])
            loss = loss + (mu / 2.0) * prox
        grads = tape.gradient(loss, variables)
        optimizer.apply_gradients(zip(grads, variables))
        return loss

    return step


def _fit_proximal_fast(self, X, global_weights, mu=None,
                       epochs=None, batch_size=None, reshape=False):
    """Remplacement de fit_proximal, a calcul identique."""
    mu = config.MU_FEDPROX if mu is None else mu
    epochs = config.LOCAL_EPOCHS if epochs is None else epochs
    batch_size = config.BATCH_SIZE if batch_size is None else batch_size

    if len(X) == 0:
        return self

    Xf = X.astype("float32")
    if reshape:
        Xf = Xf.reshape((len(Xf), -1, 1))

    gw = [tf.constant(np.asarray(v), dtype=tf.float32) for v in global_weights]
    mu_t = tf.constant(float(mu), dtype=tf.float32)

    # le pas compile est conserve sur l'instance : il n'est construit qu'une
    # fois par modele, et non a chaque round de federation
    if getattr(self, "_prox_step", None) is None:
        self._prox_step = _compiled_step(self.model, self.optimizer)

    rng = np.random.default_rng(self.seed)
    n = len(Xf)
    idx = np.arange(n)
    for _ in range(epochs):
        rng.shuffle(idx)
        for i in range(0, n, batch_size):
            xb = tf.convert_to_tensor(Xf[idx[i:i + batch_size]])
            self._prox_step(xb, gw, mu_t)
    return self


def _fit_proximal_fast_lstm(self, X, global_weights, mu=None,
                            epochs=None, batch_size=None):
    return _fit_proximal_fast(self, X, global_weights, mu=mu,
                              epochs=epochs, batch_size=batch_size,
                              reshape=True)


def apply(dense=True, lstm=True, verbose=True):
    """Installe les versions accelerees. A appeler une fois au demarrage."""
    done = []
    if dense and hasattr(models_mod, "DenseAutoencoder"):
        models_mod.DenseAutoencoder.fit_proximal = _fit_proximal_fast
        models_mod.DenseAutoencoder._prox_step = None
        done.append("DenseAutoencoder")
    if lstm and hasattr(models_mod, "LSTMAutoencoder"):
        models_mod.LSTMAutoencoder.fit_proximal = _fit_proximal_fast_lstm
        models_mod.LSTMAutoencoder._prox_step = None
        done.append("LSTMAutoencoder")
    if verbose:
        print(f"  fast_prox actif sur : {', '.join(done)}")
    return done
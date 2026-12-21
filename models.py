"""
Modeles de detection d'anomalies (II.3 et I.3.2).

Quatre detecteurs partageant une interface commune :
    fit(X_normal)      entrainement sur des fenetres normales
    score(X)           score d'anomalie, croissant avec l'anormalite
    get_weights()      parametres, pour l'agregation federee
    set_weights(w)

Les deux autoencodeurs sont parametriques et donc directement compatibles
avec FedAvg. L'Isolation Forest ne l'est pas : sa federation releve d'une
agregation d'ensembles (cf. II.3.3).
"""
import numpy as np
import tensorflow as tf
from sklearn.ensemble import IsolationForest

import config

keras = tf.keras


# ==========================================================================
# Autoencodeurs
# ==========================================================================
class DenseAutoencoder:
    """
    Autoencodeur dense w -> w/2 -> w/4 -> w/2 -> w (II.3.2).

    Modele destine au deploiement embarque : c'est le seul des trois
    suffisamment leger pour un microcontroleur.
    """

    name = "dense_ae"
    is_parametric = True

    def __init__(self, w=config.WINDOW_SIZE, lr=config.LEARNING_RATE, seed=0):
        self.w = w
        self.seed = seed
        tf.keras.utils.set_random_seed(seed)
        h1 = max(2, int(w * config.DENSE_LAYERS_RATIO[0]))
        h2 = max(2, int(w * config.DENSE_LAYERS_RATIO[1]))
        self.model = keras.Sequential([
            keras.layers.Input(shape=(w,)),
            keras.layers.Dense(h1, activation="relu"),
            keras.layers.Dense(h2, activation="relu"),      # espace latent
            keras.layers.Dense(h1, activation="relu"),
            keras.layers.Dense(w, activation="linear"),
        ], name="dense_ae")
        self.optimizer = keras.optimizers.Adam(learning_rate=lr)
        self.model.compile(optimizer=self.optimizer, loss="mse")

    def fit(self, X, epochs=config.LOCAL_EPOCHS, batch_size=config.BATCH_SIZE,
            verbose=0):
        if len(X) == 0:
            return self
        self.model.fit(X, X, epochs=epochs, batch_size=batch_size,
                       verbose=verbose, shuffle=True)
        return self

    def fit_proximal(self, X, global_weights, mu=config.MU_FEDPROX,
                     epochs=config.LOCAL_EPOCHS,
                     batch_size=config.BATCH_SIZE):
        """
        Entrainement local FedProx : ajoute le terme proximal
        (mu/2)*||w - w_global||^2 a la perte (II.4.2).
        """
        if len(X) == 0:
            return self
        gw = [tf.constant(v, dtype=tf.float32) for v in global_weights]
        ds = (tf.data.Dataset.from_tensor_slices((X.astype("float32"),))
              .shuffle(min(len(X), 4096), seed=self.seed)
              .batch(batch_size))
        for _ in range(epochs):
            for (xb,) in ds:
                with tf.GradientTape() as tape:
                    recon = self.model(xb, training=True)
                    loss = tf.reduce_mean(tf.square(xb - recon))
                    prox = tf.add_n([
                        tf.reduce_sum(tf.square(v - g))
                        for v, g in zip(self.model.trainable_variables, gw)
                    ])
                    loss = loss + (mu / 2.0) * prox
                grads = tape.gradient(loss, self.model.trainable_variables)
                self.optimizer.apply_gradients(
                    zip(grads, self.model.trainable_variables))
        return self

    def score(self, X):
        """Erreur quadratique moyenne de reconstruction par fenetre."""
        if len(X) == 0:
            return np.empty(0)
        recon = self.model.predict(X, verbose=0, batch_size=512)
        return np.mean((X - recon) ** 2, axis=1)

    def get_weights(self):
        return self.model.get_weights()

    def set_weights(self, weights):
        self.model.set_weights(weights)

    def n_params(self):
        return int(self.model.count_params())


class LSTMAutoencoder:
    """
    Autoencodeur LSTM encodeur-decodeur (II.3.2).

    Reference d'expressivite maximale, executee en simulation uniquement :
    l'entrainement d'un LSTM n'est pas realisable sur microcontroleur.
    """

    name = "lstm_ae"
    is_parametric = True

    def __init__(self, w=config.WINDOW_SIZE, lr=config.LEARNING_RATE, seed=0):
        self.w = w
        self.seed = seed
        tf.keras.utils.set_random_seed(seed)
        self.model = keras.Sequential([
            keras.layers.Input(shape=(w, 1)),
            keras.layers.LSTM(config.LSTM_UNITS, activation="tanh",
                              return_sequences=False),
            keras.layers.Dense(config.LSTM_LATENT, activation="relu"),
            keras.layers.RepeatVector(w),
            keras.layers.LSTM(config.LSTM_UNITS, activation="tanh",
                              return_sequences=True),
            keras.layers.TimeDistributed(keras.layers.Dense(1)),
        ], name="lstm_ae")
        self.optimizer = keras.optimizers.Adam(learning_rate=lr)
        self.model.compile(optimizer=self.optimizer, loss="mse")

    @staticmethod
    def _reshape(X):
        return X.reshape((len(X), -1, 1))

    def fit(self, X, epochs=config.LOCAL_EPOCHS, batch_size=config.BATCH_SIZE,
            verbose=0):
        if len(X) == 0:
            return self
        Xr = self._reshape(X)
        self.model.fit(Xr, Xr, epochs=epochs, batch_size=batch_size,
                       verbose=verbose, shuffle=True)
        return self

    def fit_proximal(self, X, global_weights, mu=config.MU_FEDPROX,
                     epochs=config.LOCAL_EPOCHS,
                     batch_size=config.BATCH_SIZE):
        if len(X) == 0:
            return self
        gw = [tf.constant(v, dtype=tf.float32) for v in global_weights]
        Xr = self._reshape(X).astype("float32")
        ds = (tf.data.Dataset.from_tensor_slices((Xr,))
              .shuffle(min(len(Xr), 4096), seed=self.seed)
              .batch(batch_size))
        for _ in range(epochs):
            for (xb,) in ds:
                with tf.GradientTape() as tape:
                    recon = self.model(xb, training=True)
                    loss = tf.reduce_mean(tf.square(xb - recon))
                    prox = tf.add_n([
                        tf.reduce_sum(tf.square(v - g))
                        for v, g in zip(self.model.trainable_variables, gw)
                    ])
                    loss = loss + (mu / 2.0) * prox
                grads = tape.gradient(loss, self.model.trainable_variables)
                self.optimizer.apply_gradients(
                    zip(grads, self.model.trainable_variables))
        return self

    def score(self, X):
        if len(X) == 0:
            return np.empty(0)
        Xr = self._reshape(X)
        recon = self.model.predict(Xr, verbose=0, batch_size=256)
        return np.mean((Xr - recon) ** 2, axis=(1, 2))

    def get_weights(self):
        return self.model.get_weights()

    def set_weights(self, weights):
        self.model.set_weights(weights)

    def n_params(self):
        return int(self.model.count_params())


# ==========================================================================
# Isolation Forest
# ==========================================================================
def window_features(X):
    """
    Cinq descripteurs par fenetre (III.2.4) :
    moyenne, ecart-type, pente, amplitude, derivee maximale absolue.

    Ce choix encode explicitement la distinction derive progressive /
    rupture brusque etablie en I.2.1.
    """
    if len(X) == 0:
        return np.empty((0, 5))
    w = X.shape[1]
    t = np.arange(w)
    t_centered = t - t.mean()
    denom = np.sum(t_centered ** 2)

    mean = X.mean(axis=1)
    std = X.std(axis=1)
    slope = ((X - mean[:, None]) * t_centered).sum(axis=1) / denom
    amplitude = X.max(axis=1) - X.min(axis=1)
    max_deriv = np.abs(np.diff(X, axis=1)).max(axis=1)

    return np.column_stack([mean, std, slope, amplitude, max_deriv])


class IsolationForestDetector:
    """
    Isolation Forest sur vecteurs de caracteristiques (II.3.2).

    Non parametrique au sens de FedAvg : sa federation releve d'une
    agregation d'ensembles d'arbres (II.3.3).
    """

    name = "iforest"
    is_parametric = False

    def __init__(self, seed=0, n_estimators=config.IFOREST_N_ESTIMATORS):
        self.seed = seed
        self.n_estimators = n_estimators
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=config.IFOREST_CONTAMINATION,
            random_state=seed,
            n_jobs=-1,
        )

    def fit(self, X, **kwargs):
        if len(X) == 0:
            return self
        self.model.fit(window_features(X))
        return self

    def score(self, X):
        """score_samples est decroissant avec l'anormalite : on l'inverse."""
        if len(X) == 0:
            return np.empty(0)
        return -self.model.score_samples(window_features(X))

    def get_weights(self):
        return self.model.estimators_

    def set_weights(self, estimators):
        """Agregation d'ensembles : remplace la foret par les arbres fournis."""
        self.model.estimators_ = list(estimators)
        self.n_estimators = len(self.model.estimators_)

    def n_params(self):
        return sum(e.tree_.node_count for e in self.model.estimators_)


# ==========================================================================
# Ligne de base : detection par seuils fixes
# ==========================================================================
class FixedThresholdDetector:
    """
    Pratique operationnelle actuelle (II.3.2) : alerte des qu'une valeur
    franchit une borne predefinie, fixee ici a k ecarts-types de la moyenne
    estimee sur les donnees normales.

    Ce n'est pas un modele appris mais la ligne de base contre laquelle
    l'apport de l'approche proposee est mesure (H4).
    """

    name = "fixed_threshold"
    is_parametric = False

    def __init__(self, k=3.0, seed=0):
        self.k = k
        self.mean_ = 0.0
        self.std_ = 1.0

    def fit(self, X, **kwargs):
        if len(X) == 0:
            return self
        self.mean_ = float(X.mean())
        self.std_ = float(X.std()) or 1.0
        return self

    def score(self, X):
        """Ecart maximal a la borne, en nombre d'ecarts-types."""
        if len(X) == 0:
            return np.empty(0)
        return np.abs((X - self.mean_) / self.std_).max(axis=1)

    def get_weights(self):
        return [np.array([self.mean_]), np.array([self.std_])]

    def set_weights(self, weights):
        self.mean_ = float(weights[0][0])
        self.std_ = float(weights[1][0])

    def n_params(self):
        return 2


MODEL_REGISTRY = {
    "dense_ae": DenseAutoencoder,
    "lstm_ae": LSTMAutoencoder,
    "iforest": IsolationForestDetector,
    "fixed_threshold": FixedThresholdDetector,
}


def build_model(name, seed=0, **kwargs):
    return MODEL_REGISTRY[name](seed=seed, **kwargs)

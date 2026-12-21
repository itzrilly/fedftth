"""
Configuration centralisee du banc experimental FedFTTH.

Toutes les valeurs numeriques des experimentations sont regroupees ici afin
d'etre citees telles quelles dans le memoire et de garantir la reproductibilite.
"""

# ---------------------------------------------------------------- donnees
NAB_DIR = "nab_data"

# Series retenues (cf. III.1.3). Les categories realKnownCause et
# realAWSCloudwatch sont celles dont la dynamique se rapproche le plus des
# metriques de supervision optique.
SERIES_WITH_ANOMALIES = [
    "realKnownCause/machine_temperature_system_failure.csv",
    "realKnownCause/ambient_temperature_system_failure.csv",
    "realKnownCause/ec2_request_latency_system_failure.csv",
    "realKnownCause/cpu_utilization_asg_misconfiguration.csv",
    "realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv",
    "realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv",
    "realAWSCloudwatch/rds_cpu_utilization_cc0c53.csv",
    "realAWSCloudwatch/ec2_network_in_257a54.csv",
    "realKnownCause/nyc_taxi.csv",
    "artificialWithAnomaly/art_daily_jumpsup.csv",
]

# Series sans anomalie, utiles a l'entrainement semi-supervise.
SERIES_NO_ANOMALY = [
    "artificialNoAnomaly/art_daily_small_noise.csv",
    "artificialNoAnomaly/art_daily_no_noise.csv",
]

# ------------------------------------------------------- pretraitement
WINDOW_SIZE = 32          # w : largeur de la fenetre glissante (III.2.3)
STRIDE_TRAIN = 1          # pas de balayage en entrainement
STRIDE_EVAL = 1           # pas de balayage en evaluation

TRAIN_FRAC = 0.50         # partition chronologique (III.2.5)
VAL_FRAC = 0.20
# le reste (0.30) constitue le test

PROBATION_PERCENT = 0.15  # convention NAB : min(0.15*N, 750) points

# ------------------------------------------------------------ federation
N_CLIENTS = 10            # K (III.3.2)
N_ROUNDS = 50             # R
LOCAL_EPOCHS = 5          # E
BATCH_SIZE = 32           # B
CLIENT_FRACTION = 1.0     # C
MU_FEDPROX = 0.01         # coefficient proximal

# ---------------------------------------------------------- deconnexions
DISCONNECT_RATES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]   # p (III.3.3)
BURST_MIN_ROUNDS = 2      # duree min d'une rafale d'indisponibilite
BURST_MAX_ROUNDS = 5

# --------------------------------------------------------------- modeles
DENSE_LAYERS_RATIO = [0.5, 0.25]   # w -> w/2 -> w/4 -> w/2 -> w
LSTM_UNITS = 32
LSTM_LATENT = 8
IFOREST_N_ESTIMATORS = 100
IFOREST_CONTAMINATION = "auto"
LEARNING_RATE = 1e-3

# ------------------------------------------------------------ evaluation
# Percentile de l'erreur de reconstruction sur la validation servant de
# seuil tau (II.1.1). Ajuste par recherche sur la validation.
THRESHOLD_PERCENTILE = 90.0

SEEDS = [0, 1, 2, 3, 4]   # cinq graines (III.3.5)

# ------------------------------------------- seuils de validation (III.4.4)
VALIDATION_THRESHOLDS = {
    "H1_latency_ms": 100.0,
    "H1_footprint_kb": 150.0,
    "H1_f1_drop_points": 3.0,
    "H2_gap_iid_points": 5.0,
    "H2_gap_noniid_points": 10.0,
    "H2_gain_over_local_points": 5.0,
    "H3_degradation_points": 10.0,
    "H4_delay_reduction_pct": 20.0,
    "H4_fp_reduction_pct": 30.0,
}

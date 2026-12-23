from prometheus_client import Counter, Histogram

# Nombre total de prédictions, réparties par période
PREDICTIONS_TOTAL = Counter(
    "dataprophet_predictions_total",
    "Total number of planting year predictions",
    ["year_range"]
)

# Durée de calcul de chaque prédiction (en secondes)
PREDICTION_DURATION = Histogram(
    "dataprophet_prediction_duration_seconds",
    "Time spent generating a planting year prediction"
)


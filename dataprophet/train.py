import os
from pathlib import Path

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

# Connexion au serveur MLflow
mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
)

# Nom de l'expérience
mlflow.set_experiment("DataProphet-RandomForest-Regression")

# Nom du modèle dans le Model Registry
MODEL_NAME = "DataProphet"

# Chemin du dataset
DATA_PATH = Path(__file__).resolve().parent / "data.pkl"

# Variable cible
TARGET = "anneedeplantation"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_pickle(DATA_PATH)

# Suppression des valeurs manquantes dans la target
df = df.dropna(subset=[TARGET])

X = df.drop(columns=[TARGET])
y = df[TARGET]

# Identification des colonnes numériques et catégorielles
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X.select_dtypes(
    include=["object"]
).columns

# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# --------------------------------------------------
# 3. DEFINE EXPERIMENTS
# --------------------------------------------------

experiments = [
    {
        "n_estimators": 50,
        "max_depth": 10
    },
    {
        "n_estimators": 100,
        "max_depth": 15
    }
]


# --------------------------------------------------
# 4. TRAIN AND LOG MODELS
# --------------------------------------------------

for params in experiments:

    with mlflow.start_run(
        run_name=f"RF_{params['n_estimators']}_{params['max_depth']}"
    ):

        # Préprocessing
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())
                    ]),
                    numeric_features
                ),
                (
                    "cat",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore"))
                    ]),
                    categorical_features
                )
            ]
        )

        # Pipeline complet
        model = Pipeline([
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=params["n_estimators"],
                    max_depth=params["max_depth"],
                    random_state=42,
                    n_jobs=-1
                )
            )
        ])

        # Entraînement
        model.fit(X_train, y_train)

        # Prédictions
        y_pred = model.predict(X_test)

        # Calcul des métriques
        mae = mean_absolute_error(y_test, y_pred)

        rmse = np.sqrt(
            mean_squared_error(y_test, y_pred)
        )

        r2 = r2_score(y_test, y_pred)

        # Enregistrement des paramètres
        mlflow.log_params(params)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("test_size", 0.2)

        # Enregistrement des métriques
        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("R2", r2)

        # Enregistrement du modèle dans MLflow
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=MODEL_NAME,
            serialization_format="cloudpickle"
            )

        # Résultats dans le terminal
        print("-----------------------------------")
        print(f"Model: {params}")
        print(f"MAE:  {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R²:   {r2:.3f}")
        print("-----------------------------------")


print("Training terminé !")

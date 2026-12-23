import os
from pathlib import Path

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient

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

mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
)

mlflow.set_experiment("DataProphet-RandomForest-Retrain")

MODEL_NAME = "DataProphet"
TARGET = "anneedeplantation"

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = Path(__file__).resolve().parent / "data.pkl"
HELP_DATA_PATH = PROJECT_ROOT / "help_data"

# Amélioration minimale requise : 1 %
MIN_IMPROVEMENT = 0.01

# Configuration du nouveau modèle
PARAMS = {
    "n_estimators": 100,
    "max_depth": 15,
    "random_state": 42
}


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_pickle(DATA_PATH)
df = df.dropna(subset=[TARGET])

print(f"Dataset initial : {len(df)} lignes")


# --------------------------------------------------
# 3. LOAD FEEDBACK DATA
# --------------------------------------------------

feedback_data = []

if HELP_DATA_PATH.exists():

    for file in HELP_DATA_PATH.iterdir():

        if file.suffix == ".pkl":
            feedback_df = pd.read_pickle(file)

        elif file.suffix == ".csv":
            feedback_df = pd.read_csv(file)

        else:
            continue

        if TARGET not in feedback_df.columns:
            raise ValueError(
                f"La colonne {TARGET} est absente de {file.name}"
            )

        feedback_df = feedback_df.dropna(subset=[TARGET])

        feedback_data.append(feedback_df)

if feedback_data:

    feedback_df = pd.concat(feedback_data, ignore_index=True)

    df = pd.concat(
        [df, feedback_df],
        ignore_index=True
    )

    print(f"Données de feedback : {len(feedback_df)} lignes")

else:
    print("Aucune donnée de feedback disponible.")


# --------------------------------------------------
# 4. PREPARE DATA
# --------------------------------------------------

base_df = pd.read_pickle(DATA_PATH)
base_df = base_df.dropna(subset=[TARGET])

X = base_df.drop(columns=[TARGET])
y = base_df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Les données de feedback sont ajoutées au train uniquement.
if feedback_data:
    feedback_df = pd.concat(feedback_data, ignore_index=True)
    feedback_df = feedback_df.dropna(subset=[TARGET])

    X_feedback = feedback_df.drop(columns=[TARGET])
    y_feedback = feedback_df[TARGET]

    X_train = pd.concat([X_train, X_feedback], ignore_index=True)
    y_train = pd.concat([y_train, y_feedback], ignore_index=True)


numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X.select_dtypes(
    include=["object"]
).columns


# --------------------------------------------------
# 5. LOAD PRODUCTION MODEL
# --------------------------------------------------

client = MlflowClient()

production_model = mlflow.sklearn.load_model(
    f"models:/{MODEL_NAME}@production"
)

production_predictions = production_model.predict(X_test)

production_rmse = np.sqrt(
    mean_squared_error(y_test, production_predictions)
)

print("-----------------------------------")
print(f"Production RMSE : {production_rmse:.2f}")


# --------------------------------------------------
# 6. TRAIN NEW MODEL
# --------------------------------------------------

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

model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "model",
        RandomForestRegressor(**PARAMS, n_jobs=-1)
    )
])

with mlflow.start_run(run_name="RandomForest_Retrain") as run:

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    mlflow.log_params(PARAMS)
    mlflow.log_param("test_size", 0.2)
    mlflow.log_param("feedback_rows", len(df) - len(base_df))

    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("RMSE", rmse)
    mlflow.log_metric("R2", r2)

    mlflow.log_metric("production_RMSE", production_rmse)

    mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        registered_model_name=MODEL_NAME,
        serialization_format="cloudpickle"
    )

    run_id = run.info.run_id


# --------------------------------------------------
# 7. COMPARE MODELS
# --------------------------------------------------

print("-----------------------------------")
print(f"Production RMSE : {production_rmse:.2f}")
print(f"New model RMSE  : {rmse:.2f}")

improvement = (
    production_rmse - rmse
) / production_rmse

print(f"Improvement : {improvement * 100:.2f} %")


# --------------------------------------------------
# 8. PROMOTE TO STAGING
# --------------------------------------------------

if improvement >= MIN_IMPROVEMENT:

    versions = client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )

    new_version = next(
        v for v in versions if v.run_id == run_id
    )

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="staging",
        version=new_version.version
    )

    print(
        f"Nouvelle version {new_version.version} promue en Staging !"
    )

else:
    print("Le nouveau modèle n'améliore pas suffisamment Production.")
    print("Aucune promotion en Staging.")

print("-----------------------------------")
print("Réentraînement terminé !")

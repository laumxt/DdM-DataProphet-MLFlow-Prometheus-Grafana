import json
import logging
from pathlib import Path

import pandas as pd

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

HELP_DATA_PATH = Path("/app/help_data")
DATA_PATH = Path("/app/data")

OUTPUT_FILE = DATA_PATH / "retrain_dataset.csv"

FEATURES = [
    "genre_bota",
    "espece",
    "stadededeveloppement",
    "hauteurarbre",
    "typenature",
    "latitude",
    "longitude",
]

TARGET = "anneedeplantation"


# --------------------------------------------------
# TASK 1: LOAD AND VALIDATE FEEDBACK
# --------------------------------------------------

def load_and_validate():

    if not HELP_DATA_PATH.exists():
        logging.warning("Feedback folder does not exist.")
        return 0

    json_files = list(HELP_DATA_PATH.glob("*.json"))

    if not json_files:
        logging.info("No feedback files available.")
        return 0

    valid_count = 0

    for file in json_files:

        with open(file, "r", encoding="utf-8") as f:
            feedback = json.load(f)

        features = feedback.get("features", {})
        label = feedback.get("label_correct")

        missing_features = [
            feature for feature in FEATURES
            if feature not in features
        ]

        if missing_features:
            raise ValueError(
                f"Missing features in {file.name}: {missing_features}"
            )

        if label is None:
            raise ValueError(
                f"Missing target label in {file.name}"
            )

        if not isinstance(label, (int, float)):
            raise ValueError(
                f"Invalid planting year in {file.name}"
            )

        valid_count += 1

    logging.info("%s feedback files validated.", valid_count)

    return valid_count


# --------------------------------------------------
# TASK 2: PREPARE DATASET
# --------------------------------------------------

def prepare_dataset():

    DATA_PATH.mkdir(parents=True, exist_ok=True)

    records = []

    for file in HELP_DATA_PATH.glob("*.json"):

        with open(file, "r", encoding="utf-8") as f:
            feedback = json.load(f)

        record = feedback["features"].copy()
        record[TARGET] = feedback["label_correct"]

        records.append(record)

    columns = FEATURES + [TARGET]

    df = pd.DataFrame(records, columns=columns)

    df.to_csv(OUTPUT_FILE, index=False)

    logging.info(
        "Dataset created: %s (%s rows)",
        OUTPUT_FILE,
        len(df)
    )


# --------------------------------------------------
# DAG DEFINITION
# --------------------------------------------------

with DAG(
    dag_id="dag_preprocessing",
    description="Validate feedback and prepare retraining dataset",
    start_date=days_ago(1),
    schedule_interval=None,
    catchup=False,
    tags=["dataprophet", "preprocessing"],
) as dag:

    validate_task = PythonOperator(
        task_id="load_and_validate",
        python_callable=load_and_validate,
    )

    prepare_task = PythonOperator(
        task_id="prepare_dataset",
        python_callable=prepare_dataset,
    )

    validate_task >> prepare_task


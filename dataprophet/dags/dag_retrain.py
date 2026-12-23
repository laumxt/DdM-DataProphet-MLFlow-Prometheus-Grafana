import os
import sys
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

from mlflow.tracking import MlflowClient


PROJECT_PATH = Path("/app")
sys.path.insert(0, str(PROJECT_PATH))

os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow:5000"


def run_retraining():

    from retrain import retrain

    run_id = retrain()

    if not run_id:
        raise ValueError("Le réentraînement n'a pas généré de run MLflow.")

    print(f"Réentraînement terminé. MLflow run ID : {run_id}")

    return run_id


def verify_mlflow_run(**context):

    run_id = context["ti"].xcom_pull(
        task_ids="run_retraining"
    )

    client = MlflowClient(
        tracking_uri="http://mlflow:5000"
    )

    run = client.get_run(run_id)

    if run.info.status != "FINISHED":
        raise ValueError(
            f"Le run MLflow n'est pas terminé : {run.info.status}"
        )

    print(f"Run MLflow vérifié : {run_id}")


with DAG(
    dag_id="dag_retrain",
    description="Retrain RandomForest using validated feedback",
    start_date=days_ago(1),
    schedule_interval=None,
    catchup=False,
    tags=["dataprophet", "retraining"],
) as dag:

    retrain_task = PythonOperator(
        task_id="run_retraining",
        python_callable=run_retraining,
    )

    verify_task = PythonOperator(
        task_id="verify_mlflow_run",
        python_callable=verify_mlflow_run,
    )

    retrain_task >> verify_task


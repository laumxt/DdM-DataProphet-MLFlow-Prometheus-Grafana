import logging

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

from mlflow.tracking import MlflowClient


MLFLOW_TRACKING_URI = "http://mlflow:5000"
MODEL_NAME = "DataProphet"
MIN_IMPROVEMENT = 0.01


def evaluate_model():

    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    # Recuperar el modelo actualmente en producción
    production_model = client.get_model_version_by_alias(
        MODEL_NAME, "production"
    )

    production_run = client.get_run(production_model.run_id)
    production_rmse = production_run.data.metrics["RMSE"]

    # Recuperar la última versión registrada
    versions = client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )

    candidate = max(versions, key=lambda version: int(version.version))

    # Evitar comparar el modelo consigo mismo
    if candidate.version == production_model.version:
        logging.info("El último modelo ya está en producción.")
        return

    candidate_run = client.get_run(candidate.run_id)
    candidate_rmse = candidate_run.data.metrics["RMSE"]

    # Calcular la mejora relativa
    improvement = (
        production_rmse - candidate_rmse
    ) / production_rmse

    logging.info("RMSE producción: %.4f", production_rmse)
    logging.info("RMSE candidato: %.4f", candidate_rmse)
    logging.info("Mejora: %.2f%%", improvement * 100)

    if improvement >= MIN_IMPROVEMENT:

        client.set_registered_model_alias(
            MODEL_NAME,
            "production",
            candidate.version
        )

        logging.info(
            "Modelo versión %s promovido a producción.",
            candidate.version
        )

    else:
        logging.info(
            "El modelo candidato no mejora lo suficiente. "
            "Se mantiene la versión %s en producción.",
            production_model.version
        )


with DAG(
    dag_id="dag_deploy",
    description="Evaluate and promote the best DataProphet model",
    start_date=days_ago(1),
    schedule_interval=None,
    catchup=False,
    tags=["dataprophet", "deployment"],
) as dag:

    deploy_task = PythonOperator(
        task_id="evaluate_and_deploy",
        python_callable=evaluate_model,
    )
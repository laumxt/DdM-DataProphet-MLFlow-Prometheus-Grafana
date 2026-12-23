from airflow import DAG
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.utils.dates import days_ago


with DAG(
    dag_id="dag_mlops_weekly",
    description="Weekly orchestration of the DataProphet MLOps pipeline",
    start_date=days_ago(1),
    schedule_interval="0 6 * * 1",
    catchup=False,
    tags=["dataprophet", "mlops", "weekly"],
) as dag:

    preprocessing = TriggerDagRunOperator(
        task_id="trigger_preprocessing",
        trigger_dag_id="dag_preprocessing",
        wait_for_completion=True,
        deferrable=True,
    )

    retraining = TriggerDagRunOperator(
        task_id="trigger_retraining",
        trigger_dag_id="dag_retrain",
        wait_for_completion=True,
        deferrable=True,
    )

    deployment = TriggerDagRunOperator(
        task_id="trigger_deployment",
        trigger_dag_id="dag_deploy",
        wait_for_completion=True,
        deferrable=True,
    )

    preprocessing >> retraining >> deployment


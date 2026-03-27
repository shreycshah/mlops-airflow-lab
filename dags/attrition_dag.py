# Import necessary libraries and modules
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from airflow import DAG
from airflow.operators.python_operator import PythonOperator
from airflow.operators.python import BranchPythonOperator
from datetime import datetime, timedelta
from src.pipeline import load_data, preprocess_data, train_model, evaluate_model, predict

# NOTE:
# In Airflow 3.x, enable XCom pickling via environment variable:
# export AIRFLOW__CORE__ENABLE_XCOM_PICKLING=True

# Define default arguments for the DAG
default_args = {
    'owner': 'your_name',
    'start_date': datetime(2026, 1, 15),
    'retries': 0,
    'retry_delay': timedelta(minutes=5),
}

# Create the DAG using context manager
with DAG(
    'Employee_Attrition_Pipeline',
    default_args=default_args,
    description='ML pipeline for employee attrition prediction with branching logic',
    schedule_interval=None,
    catchup=False,
) as dag:

    # Task 1: Load raw data from CSV
    load_data_task = PythonOperator(
        task_id='load_data_task',
        python_callable=load_data,
    )

    # Task 2: Preprocess data (encode categoricals, split features/target)
    preprocess_task = PythonOperator(
        task_id='preprocess_task',
        python_callable=preprocess_data,
        op_args=[load_data_task.output],
    )

    # Task 3: Train a Decision Tree model and save it
    train_model_task = PythonOperator(
        task_id='train_model_task',
        python_callable=train_model,
        op_args=[preprocess_task.output],
    )

    # Task 4: Evaluate model accuracy and decide next step (BRANCH)
    evaluate_task = BranchPythonOperator(
        task_id='evaluate_task',
        python_callable=evaluate_model,
        op_args=[train_model_task.output],
    )

    # Task 5a: If model is good enough, predict on test data
    predict_task = PythonOperator(
        task_id='predict_task',
        python_callable=predict,
    )

    # Task 5b: If model is not good enough, log a warning
    notify_task = PythonOperator(
        task_id='notify_poor_model_task',
        python_callable=lambda: print("Model accuracy below threshold. Retrain with better features."),
    )

    # Set task dependencies
    load_data_task >> preprocess_task >> train_model_task >> evaluate_task
    evaluate_task >> [predict_task, notify_task]


if __name__ == "__main__":
    dag.test()
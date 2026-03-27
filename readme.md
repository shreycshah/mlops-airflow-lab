# Airflow Lab: Employee Attrition Prediction Pipeline

## Overview

This lab walks you through building an Apache Airflow DAG that orchestrates an end-to-end machine learning pipeline. The DAG loads employee data, preprocesses it, trains a Decision Tree classifier to predict employee attrition, and uses a **BranchPythonOperator** to conditionally route to either a prediction step or a notification step based on model accuracy. By the end of this lab, you will understand how to define tasks, pass data between them using XCom, and implement conditional branching in Airflow — all running inside Docker.

---

## Original Lab Reference

The original lab built a K-Means clustering pipeline on a credit card customer dataset with a linear 4-task DAG (load → preprocess → build model → elbow method evaluation).

**Original Repository:** https://github.com/raminmohammadi/MLOps/tree/main/Labs/Airflow_Labs/Lab_1

### Changes from Original

| Aspect | Original Lab | This Lab |
|---|---|---|
| **Dataset** | Credit card customers | Employee attrition (synthetic HR data) |
| **ML Task** | K-Means clustering + Elbow method | Decision Tree classification |
| **DAG Shape** | Linear (4 tasks) | Branching (5 tasks with conditional path) |
| **New Concept** | — | `BranchPythonOperator` for conditional routing |
| **Evaluation** | KneeLocator for optimal k | Accuracy threshold check → branch to predict or notify |

---

## Project Structure

```
airflow_attrition_lab/
├── dags/
│   └── attrition_dag.py           # Airflow DAG definition
├── src/
│   ├── __init__.py                # Makes src a Python package
│   ├── generate_data.py               # Script to generate synthetic datasets
│   └── pipeline.py                # ML pipeline functions (load, preprocess, train, evaluate, predict)
├── data/
│   ├── employees.csv              # Training dataset (1,000 rows)
│   └── test_employees.csv         # Test dataset (5 rows, no target column)
├── model/                         # Saved model output (created at runtime)
├── docker-compose.yaml            # Docker Compose configuration for Airflow
├── .env                           # Environment variables (AIRFLOW_UID)
└── README.md
```

### DAG Structure

```
    [load_data_task]
          │
          ▼
    [preprocess_task]
          │
          ▼
    [train_model_task]
          │
          ▼
    [evaluate_task]              ← BranchPythonOperator
        /       \
       ▼         ▼
[predict_task]  [notify_poor_model_task]
```

At runtime, `evaluate_task` checks if training accuracy ≥ 0.75. Only one downstream task executes.

---

## How to Run

### Prerequisites

- Docker Desktop installed and running (allocate at least 4GB memory)
- Python 3.8+ (for dataset generation only)

### Step 1: Clone and navigate to the project

```bash
cd airflow_attrition_lab
```

### Step 2: Generate the synthetic dataset

```bash
python generate_data.py
```

This creates `data/employees.csv` and `data/test_employees.csv`.

### Step 3: Create required directories and environment file

```bash
mkdir -p ./dags ./logs ./plugins ./config ./model ./src
echo "AIRFLOW_UID=$(id -u)" > .env
```

### Step 4: Ensure `src/__init__.py` exists

```bash
touch src/__init__.py
```

### Step 5: Initialize the Airflow database

```bash
docker compose up airflow-init
```

Wait for `exited with code 0`.

### Step 6: Start Airflow

```bash
docker compose up
```

Wait until you see the health check log:

```
airflow-webserver-1  | "GET /health HTTP/1.1" 200
```

### Step 7: Open the Airflow UI

Navigate to [http://localhost:8080](http://localhost:8080) and log in:

- **Username:** `airflow2`
- **Password:** `airflow2`

### Step 8: Trigger the DAG

1. Find `Employee_Attrition_Pipeline` in the DAGs list
2. Toggle the switch to **On**
3. Click the **Play button** (Trigger DAG)

### Step 9: Monitor execution

Switch to **Graph View** to watch tasks execute. After `evaluate_task`, observe that only one branch turns green (executed) while the other is skipped — this is the `BranchPythonOperator` in action.

Click on individual tasks → **Log** to see outputs like training accuracy and predictions.

### Step 10: Verify results

#### DAG List — Successful Run

![DAG List](assets/dag_list.png)

#### Graph View — Branching Structure

Notice how only one branch (green) executed while the other was skipped (pink), demonstrating the `BranchPythonOperator` in action.

![Graph View](assets/graph_view.png)

### Step 11: Stop all containers

```bash
docker compose down
```

import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import pickle
import os
import base64


def load_data():
    """
    Loads employee data from CSV, serializes it, and returns
    a base64-encoded string (JSON-safe for XCom).
    """
    print("Loading employee data...")
    df = pd.read_csv(os.path.join(os.path.dirname(__file__), "../data/employees.csv"))
    serialized = pickle.dumps(df)
    return base64.b64encode(serialized).decode("ascii")


def preprocess_data(data_b64: str):
    """
    Decodes the data, drops nulls, encodes categorical columns,
    splits into features (X) and target (y), and returns both serialized.
    """
    data_bytes = base64.b64decode(data_b64)
    df = pickle.loads(data_bytes)

    # Drop missing values
    df = df.dropna()

    # Encode 'overtime' column: Yes=1, No=0
    df['overtime'] = df['overtime'].map({'Yes': 1, 'No': 0})

    # Encode target: Yes=1, No=0
    df['attrition'] = df['attrition'].map({'Yes': 1, 'No': 0})

    # Separate features and target
    X = df.drop(columns=['attrition'])
    y = df['attrition']

    payload = {'X': X, 'y': y}
    serialized = pickle.dumps(payload)
    return base64.b64encode(serialized).decode("ascii")


def train_model(data_b64: str):
    """
    Trains a DecisionTreeClassifier on the preprocessed data,
    saves the model to disk, and returns training accuracy.
    """
    data_bytes = base64.b64decode(data_b64)
    payload = pickle.loads(data_bytes)

    X = payload['X']
    y = payload['y']

    # Train Decision Tree
    clf = DecisionTreeClassifier(random_state=42, max_depth=5)
    clf.fit(X, y)

    accuracy = clf.score(X, y)
    print(f"Training accuracy: {accuracy:.4f}")

    # Save model
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "attrition_model.pkl")

    with open(model_path, "wb") as f:
        pickle.dump(clf, f)

    print(f"Model saved to {model_path}")
    return float(accuracy)


def evaluate_model(accuracy: float):
    """
    BranchPythonOperator callable:
    Returns the task_id of the next task to run based on accuracy.
    """
    threshold = 0.75
    print(f"Accuracy: {accuracy:.4f}, Threshold: {threshold}")

    if accuracy >= threshold:
        print("Model passed evaluation. Proceeding to prediction.")
        return 'predict_task'
    else:
        print("Model did not meet threshold. Routing to notification.")
        return 'notify_poor_model_task'


def predict():
    """
    Loads the saved model and runs prediction on test data.
    """
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model", "attrition_model.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    test_df = pd.read_csv(os.path.join(os.path.dirname(__file__), "../data/test_employees.csv"))

    # Encode overtime in test data the same way
    test_df['overtime'] = test_df['overtime'].map({'Yes': 1, 'No': 0})

    predictions = model.predict(test_df)
    labels = ["Stay" if p == 0 else "Leave" for p in predictions]

    for i, label in enumerate(labels):
        print(f"Employee {i+1}: Predicted -> {label}")

    return labels
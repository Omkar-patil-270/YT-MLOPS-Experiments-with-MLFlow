import mlflow
import mlflow.sklearn

from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns


# 1. Set MLflow Tracking URI
mlflow.set_tracking_uri("http://127.0.0.1:5000")


# 2. Load Wine Dataset
wine = load_wine()

X = wine.data
y = wine.target


# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.10,
    random_state=42
)


# 4. Define Model Parameters
max_depth = 10
n_estimators = 5


# 5. Set Experiment
mlflow.set_experiment("YT-MLOPS-Exp1")


# 6. Start MLflow Run
with mlflow.start_run():

    # Create Random Forest Model
    rf = RandomForestClassifier(
        max_depth=max_depth,
        n_estimators=n_estimators,
        random_state=42
    )

    # Train Model
    rf.fit(X_train, y_train)


    # 7. Make Predictions
    y_pred = rf.predict(X_test)


    # 8. Calculate Metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, average="weighted"
    )

    recall = recall_score(
        y_test, y_pred, average="weighted"
    )

    f1 = f1_score(
        y_test, y_pred, average="weighted"
    )

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)


    # 9. Log Parameters
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("n_estimators", n_estimators)


    # 10. Log Metrics
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)


    # 11. Create Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=wine.target_names,
        yticklabels=wine.target_names
    )

    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title("Confusion Matrix")

    plt.tight_layout()

    # Save Plot
    plt.savefig("Confusion-matrix.png")

    plt.close()


    # 12. Log Artifacts
    mlflow.log_artifact("Confusion-matrix.png")
    mlflow.log_artifact(__file__)


    # 13. Set Tags
    mlflow.set_tags({
        "Author": "Omkar",
        "Project": "Wine Classification"
    })


    # 14. Log Model
    mlflow.sklearn.log_model(
        rf,
        name="Random-Forest-Model",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
    )


    print("Experiment completed successfully!")
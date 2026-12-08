import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# 1. Remote MLflow configuration

mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")

mlflow.set_experiment("/Shared/Breast-Cancer-Remote")

MODEL_NAME = "workspace.ml_models.breast_cancer_rf"


# 2. Load dataset

data = load_breast_cancer(as_frame=True)

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 3. Define multiple model configurations

models = [
    {
        "n_estimators": 100,
        "max_depth": 5
    },
    {
        "n_estimators": 200,
        "max_depth": 10
    }
]


# 4. Train and register models remotely

for config in models:

    with mlflow.start_run() as run:

        model = RandomForestClassifier(
            **config,
            random_state=42
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        signature = infer_signature(
            X_train,
            model.predict(X_train)
        )

        mlflow.log_params(config)
        mlflow.log_metric("accuracy", accuracy)

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=X_test.iloc[:5],
            registered_model_name=MODEL_NAME
        )

        print("--------------------------------")
        print("Model Registered Successfully!")
        print("Run ID:", run.info.run_id)
        print("Model Version:", model_info.registered_model_version)
        print("Accuracy:", accuracy)


print("\nAll models registered remotely!")
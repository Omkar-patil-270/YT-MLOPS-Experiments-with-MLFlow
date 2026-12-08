import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")

MODEL_NAME = "workspace.ml_models.breast_cancer_rf"

client = MlflowClient()

# Retrieve registered versions
versions = client.search_model_versions(
    f"name='{MODEL_NAME}'"
)

# Compare model versions
best_version = None
best_accuracy = -1

for version in versions:

    run = client.get_run(version.run_id)

    accuracy = run.data.metrics.get("accuracy", 0)

    print(
        f"Version: {version.version}, "
        f"Accuracy: {accuracy}"
    )

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_version = version.version

# Assign champion
client.set_registered_model_alias(
    MODEL_NAME,
    "champion",
    best_version
)

print("\nChampion Assigned!")
print("Version:", best_version)
print("Accuracy:", best_accuracy)
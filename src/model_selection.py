import mlflow
from mlflow import MlflowClient

# 1. Connect to MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()

# 2. Registered Model Name
model_name = "Breast-Cancer-RF"

# 3. Get all registered versions
versions = client.search_model_versions(
    f"name='{model_name}'"
)

# 4. Compare model versions
best_version = None
best_accuracy = -1

print("\nModel Comparison\n")

for version in versions:

    run_id = version.run_id

    run = client.get_run(run_id)

    accuracy = run.data.metrics.get("test_accuracy", 0)

    print(
        f"Version: {version.version}, "
        f"Accuracy: {accuracy}"
    )

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_version = version.version


# 5. Select Best Model
print("\nBest Model Selected")

print("Version:", best_version)
print("Accuracy:", best_accuracy)


# 6. Assign Champion Alias
if best_version is not None:

    client.set_registered_model_alias(
        name=model_name,
        alias="champion",
        version=best_version
    )

    print("\nChampion Model Assigned Successfully!")
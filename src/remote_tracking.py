import mlflow

# Connect to Databricks remote tracking
mlflow.set_tracking_uri("databricks")

# Use Databricks Model Registry
mlflow.set_registry_uri("databricks-uc")

# Create remote experiment
mlflow.set_experiment("/Shared/Breast-Cancer-Remote")

print("Connected to Databricks!")

# Log a test experiment
with mlflow.start_run():

    mlflow.log_param("model", "Random Forest")
    mlflow.log_param("n_estimators", 100)

    mlflow.log_metric("accuracy", 0.9561)

    mlflow.set_tag("environment", "remote")

print("Remote experiment logged successfully!")     
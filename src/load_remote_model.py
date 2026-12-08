import mlflow

mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")

MODEL_NAME = "workspace.ml_models.breast_cancer_rf"

model_uri = f"models:/{MODEL_NAME}@champion"

model = mlflow.sklearn.load_model(model_uri)

print("Remote Champion Model Loaded Successfully!")

print("Model:", model)
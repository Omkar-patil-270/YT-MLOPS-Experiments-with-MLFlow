import mlflow
import pandas as pd
from sklearn.datasets import load_breast_cancer

# 1. Connect to MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# 2. Load champion model
model_uri = "models:/Breast-Cancer-RF@champion"

model = mlflow.sklearn.load_model(model_uri)

print("Champion Model Loaded Successfully!")

# 3. Load sample data
data = load_breast_cancer()

X = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

# 4. Take one sample
sample = X.iloc[[0]]

# 5. Make prediction
prediction = model.predict(sample)

print("Prediction:", prediction)

# 6. Actual result
print("Actual:", data.target[0])
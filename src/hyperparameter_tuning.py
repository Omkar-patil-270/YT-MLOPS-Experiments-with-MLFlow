import mlflow
import mlflow.sklearn

import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV

from sklearn.metrics import accuracy_score


# 1. Set MLflow Tracking URI
mlflow.set_tracking_uri("http://127.0.0.1:5000")


# 2. Load Dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")


# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 4. Create Random Forest Model
rf = RandomForestClassifier(random_state=42)


# 5. Define Hyperparameter Grid
param_grid = {
    "n_estimators": [20, 100, 200],
    "max_depth": [None, 20, 40, 60]
}


# 6. Configure GridSearchCV
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    n_jobs=-1,
    verbose=2,
    scoring="accuracy"
)


# 7. Set MLflow Experiment
mlflow.set_experiment("breast-cancer-rf-hp")


# 8. Start Parent Run
with mlflow.start_run(run_name="Hyperparameter-Tuning"):

    # Execute Hyperparameter Tuning
    grid_search.fit(X_train, y_train)


    # 9. Log Child Runs
    for i, params in enumerate(grid_search.cv_results_["params"]):

        with mlflow.start_run(
            run_name=f"Child-Run-{i+1}",
            nested=True
        ):

            mlflow.log_params(params)

            mlflow.log_metric(
                "cv_accuracy",
                grid_search.cv_results_["mean_test_score"][i]
            )


    # 10. Get Best Parameters and Score
    best_params = grid_search.best_params_

    best_score = grid_search.best_score_

    print("Best Parameters:", best_params)

    print("Best CV Accuracy:", best_score)


    # 11. Evaluate Best Model on Test Data
    best_model = grid_search.best_estimator_

    y_pred = best_model.predict(X_test)

    test_accuracy = accuracy_score(y_test, y_pred)

    print("Test Accuracy:", test_accuracy)


    # 12. Log Best Parameters
    mlflow.log_params(best_params)


    # 13. Log Metrics
    mlflow.log_metric("best_cv_accuracy", best_score)

    mlflow.log_metric("test_accuracy", test_accuracy)


    # 14. Log Training Dataset
    train_df = X_train.copy()

    train_df["target"] = y_train

    train_dataset = mlflow.data.from_pandas(train_df)

    mlflow.log_input(train_dataset, context="training")


    # 15. Log Testing Dataset
    test_df = X_test.copy()

    test_df["target"] = y_test

    test_dataset = mlflow.data.from_pandas(test_df)

    mlflow.log_input(test_dataset, context="testing")


    # 16. Log Source Code
    mlflow.log_artifact(__file__)


    # 17. Log Best Model
    mlflow.sklearn.log_model(
        best_model,
        name="random_forest",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
    )


    # 18. Set Tags
    mlflow.set_tags({
        "author": "Omkar",
        "project": "Breast Cancer Classification",
        "technique": "GridSearchCV"
    })


    print("Hyperparameter tuning completed successfully!")
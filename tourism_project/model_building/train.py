# Model building with MLflow experiment tracking + registration of the best model on the Hugging Face model hub
import os
import time
import joblib
import requests
import mlflow
import mlflow.sklearn
import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from huggingface_hub import HfApi, create_repo
from huggingface_hub.utils import RepositoryNotFoundError

HF_USER = "ninadgl45"
DATASET_REPO = f"{HF_USER}/tourism-dataset"
MODEL_REPO = f"{HF_USER}/tourism-wellness-model"
MODEL_FILE = "best_tourism_model_v1.joblib"
THRESHOLD = 0.45
api = HfApi(token=os.getenv("HF_TOKEN"))

# ---------------- MLflow set-up ----------------
connected = False
for _ in range(30):                      # wait up to ~60 s for the server
    try:
        requests.get("http://localhost:5000", timeout=2)
        connected = True
        break
    except Exception:
        time.sleep(2)

if connected:
    mlflow.set_tracking_uri("http://localhost:5000")
    print("Using MLflow server at http://localhost:5000")
else:
    mlflow.set_tracking_uri("file:./mlruns")
    print("MLflow server not reachable - logging to local ./mlruns folder instead")
mlflow.set_experiment("tourism-wellness-package")

# ---------------- Load data ----------------
Xtrain = pd.read_csv(f"hf://datasets/{DATASET_REPO}/Xtrain.csv")
Xtest = pd.read_csv(f"hf://datasets/{DATASET_REPO}/Xtest.csv")
ytrain = pd.read_csv(f"hf://datasets/{DATASET_REPO}/ytrain.csv").squeeze()
ytest = pd.read_csv(f"hf://datasets/{DATASET_REPO}/ytest.csv").squeeze()

numeric_features = ["Age", "CityTier", "NumberOfPersonVisiting", "PreferredPropertyStar", "NumberOfTrips",
                    "Passport", "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome",
                    "PitchSatisfactionScore", "NumberOfFollowups", "DurationOfPitch"]
categorical_features = ["TypeofContact", "Occupation", "Gender", "MaritalStatus", "Designation", "ProductPitched"]

# ---------------- Pre-processing ----------------
preprocessor = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric_features),
    (make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), categorical_features),
)

# ---------------- Candidate models + hyper-parameter grids ----------------
class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]
candidates = {
    "RandomForest": (
        RandomForestClassifier(random_state=42, class_weight="balanced"),
        {"randomforestclassifier__n_estimators": [100, 200],
         "randomforestclassifier__max_depth": [10, None],
         "randomforestclassifier__min_samples_leaf": [1, 2]},
    ),
    "GradientBoosting": (
        GradientBoostingClassifier(random_state=42),
        {"gradientboostingclassifier__n_estimators": [100, 200],
         "gradientboostingclassifier__learning_rate": [0.05, 0.1],
         "gradientboostingclassifier__max_depth": [3, 5]},
    ),
    "XGBoost": (
        xgb.XGBClassifier(random_state=42, eval_metric="logloss", scale_pos_weight=class_weight),
        {"xgbclassifier__n_estimators": [100, 200],
         "xgbclassifier__max_depth": [3, 5],
         "xgbclassifier__learning_rate": [0.05, 0.1]},
    ),
}

def evaluate(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba)}

# ---------------- Train, tune and track ----------------
results, best_name, best_model, best_f1 = [], None, None, -1
for name, (model, grid) in candidates.items():
    pipe = make_pipeline(preprocessor, model)
    gs = GridSearchCV(pipe, grid, cv=3, scoring="f1", n_jobs=-1)

    with mlflow.start_run(run_name=name):
        gs.fit(Xtrain, ytrain)

        # log every hyper-parameter combination as a nested run
        for i, params in enumerate(gs.cv_results_["params"]):
            with mlflow.start_run(run_name=f"{name}_combo_{i}", nested=True):
                mlflow.log_params(params)
                mlflow.log_metric("mean_cv_f1", gs.cv_results_["mean_test_score"][i])

        best = gs.best_estimator_
        train_m = evaluate(best, Xtrain, ytrain)
        test_m = evaluate(best, Xtest, ytest)

        mlflow.log_params(gs.best_params_)
        mlflow.log_param("classification_threshold", THRESHOLD)
        mlflow.log_metrics({f"train_{k}": v for k, v in train_m.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})
        # mlflow.sklearn.log_model(best, "model")
        mlflow.sklearn.log_model(best, "model", serialization_format="cloudpickle")

    results.append({"model": name, **{f"test_{k}": round(v, 4) for k, v in test_m.items()}})
    print(f"{name}: best params = {gs.best_params_}")
    if test_m["f1"] > best_f1:
        best_f1, best_name, best_model = test_m["f1"], name, best

print("\nModel comparison (test set):")
print(pd.DataFrame(results).to_string(index=False))
print(f"\nBest model: {best_name} (test F1 = {best_f1:.4f})")

# ---------------- Register best model on the Hugging Face model hub ----------------
joblib.dump(best_model, MODEL_FILE)
try:
    api.repo_info(repo_id=MODEL_REPO, repo_type="model")
    print(f"Model repo '{MODEL_REPO}' already exists.")
except RepositoryNotFoundError:
    create_repo(repo_id=MODEL_REPO, repo_type="model", private=False, token=os.getenv("HF_TOKEN"))
    print(f"Model repo '{MODEL_REPO}' created.")
api.upload_file(path_or_fileobj=MODEL_FILE, path_in_repo=MODEL_FILE, repo_id=MODEL_REPO, repo_type="model")
print("Best model registered on Hugging Face model hub.")

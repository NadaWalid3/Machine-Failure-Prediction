import os

# Keep BLAS thread pools small on memory-limited machines.
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"

"""Train and save the AI4I failure prediction pipeline."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "ai4i2020.csv"
ARTIFACT_DIR = ROOT / "artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "ai4i_failure_pipeline.joblib"
TARGET = "Machine failure"
NUMERIC = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
CATEGORICAL = ["Type"]
FEATURES = NUMERIC + CATEGORICAL
SEED = 42


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH).drop_duplicates().copy()
    df["Type"] = df["Type"].astype("string").str.strip().str.upper()
    X = df[FEATURES]
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )

    prep = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), NUMERIC),
        ("category", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), CATEGORICAL)
    ])
    pipe = Pipeline([
        ("prep", prep),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED))
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = GridSearchCV(
        pipe, {"model__C": [0.1, 1.0, 10.0]}, cv=cv,
        scoring="average_precision", n_jobs=-1, refit=True
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    scores = model.predict_proba(X_test)[:, 1]
    preds = (scores >= 0.5).astype(int)
    metrics = {
        "average_precision": float(average_precision_score(y_test, scores)),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "precision_at_0_5": float(precision_score(y_test, preds, zero_division=0)),
        "recall_at_0_5": float(recall_score(y_test, preds, zero_division=0)),
        "f1_at_0_5": float(f1_score(y_test, preds, zero_division=0)),
        "test_prevalence": float(y_test.mean()),
        "cv_average_precision": float(search.best_score_),
    }
    artifact = {
        "pipeline": model,
        "metadata": {
            "artifact_version": 1,
            "features": FEATURES,
            "numeric_features": NUMERIC,
            "categorical_features": CATEGORICAL,
            "target": TARGET,
            "threshold_example": 0.5,
            "best_params": search.best_params_,
            "metrics": metrics,
            "feature_ranges": {
                name: [float(X_train[name].min()), float(X_train[name].max())]
                for name in NUMERIC
            },
            "type_values": sorted(X_train["Type"].dropna().unique().tolist()),
            "rows": int(len(df)),
            "positive_rate": float(y.mean()),
        },
    }
    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(artifact, ARTIFACT_PATH)
    print(json.dumps({"artifact": str(ARTIFACT_PATH), **metrics}, indent=2))


if __name__ == "__main__":
    main()


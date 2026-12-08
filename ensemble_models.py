"""Эксперимент с ансамблем или полносвязной нейронной сетью."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from grader_contracts.ensembles import EnsembleInput, EnsembleResult


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)], remainder="drop")


def _add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(df).copy()
    cols = {str(c).lower(): c for c in X.columns}
    amt_col = next((cols[k] for k in cols if "amount" in k), cols.get("attribute5"))
    dur_col = next((cols[k] for k in cols if "duration" in k), cols.get("attribute2"))
    age_col = next((cols[k] for k in cols if "age" in k), cols.get("attribute13"))

    if amt_col and dur_col:
        amt = pd.to_numeric(X[amt_col], errors="coerce").fillna(0.0)
        dur = pd.to_numeric(X[dur_col], errors="coerce").replace(0, 1).fillna(1.0)
        X["monthly_payment_proxy"] = amt / dur
        X["log_credit_amount"] = np.log1p(np.maximum(amt, 0.0))
    if amt_col and age_col:
        amt = pd.to_numeric(X[amt_col], errors="coerce").fillna(0.0)
        age = pd.to_numeric(X[age_col], errors="coerce").replace(0, 18).fillna(18.0)
        X["amount_to_age_ratio"] = amt / age
    return X


def _build_soft_stacking_pipeline(X_train: pd.DataFrame, seed: int) -> Pipeline:
    estimators = [
        ("gb", GradientBoostingClassifier(n_estimators=180, learning_rate=0.05, max_depth=3, subsample=0.8, min_samples_leaf=10, random_state=seed)),
        ("rf", RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=4, max_features="sqrt", class_weight="balanced_subsample", random_state=seed, n_jobs=1)),
        ("et", ExtraTreesClassifier(n_estimators=300, max_depth=10, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", random_state=seed, n_jobs=1)),
        ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=1.5, max_iter=400, early_stopping=True, validation_fraction=0.15, n_iter_no_change=15, random_state=seed)),
    ]
    stacking = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=0.5, random_state=seed),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        stack_method="predict_proba",
        n_jobs=1,
    )
    return Pipeline([("prep", _build_preprocessor(X_train)), ("model", stacking)])
def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    """Задание: Обучите выбранную модель и верните вероятности, метки и метрики на test."""
    X_train = _add_domain_features(data.train_features)
    X_test = _add_domain_features(data.test_features)
    y_train = np.asarray(data.train_target).ravel()
    y_test = np.asarray(data.test_target).ravel()

    pipeline = _build_soft_stacking_pipeline(X_train, seed=data.random_seed)
    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return EnsembleResult(
        model_name="SoftStacking(GB + RF + ExtraTrees + MLP -> LogReg)",
        probabilities=probabilities,
        predictions=predictions,
        roc_auc=float(roc_auc_score(y_test, probabilities)),
        accuracy=float(accuracy_score(y_test, predictions)),
        precision=float(precision_score(y_test, predictions, zero_division=0)),
        recall=float(recall_score(y_test, predictions, zero_division=0)),
        f1=float(f1_score(y_test, predictions, zero_division=0)),
    )


def _run_all_experiments_and_save(csv_path: str = "german.csv", seed: int = 42) -> None:
    df = pd.read_csv(csv_path, sep=None, engine='python')
    target_candidates = [c for c in df.columns if str(c).lower() in {"target", "class", "default", "y", "credit_risk", 'creditability'}]
    target_col = target_candidates[0] if target_candidates else df.columns[0]

    X = df.drop(columns=[target_col])
    y_raw = df[target_col]
    y = (y_raw == 2).astype(int) if set(y_raw.dropna().unique()) == {1, 2} else y_raw.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_tr_fe, X_te_fe = _add_domain_features(X_train), _add_domain_features(X_test)
    prep = _build_preprocessor(X_tr_fe)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    candidates: dict[str, Any] = {
        "RandomForest (baseline)": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1),
        "RandomForest (tuned)": RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=4, class_weight="balanced_subsample", random_state=seed, n_jobs=1),
        "ExtraTrees (tuned)": ExtraTreesClassifier(n_estimators=300, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=1),
        "GradientBoosting (tuned)": GradientBoostingClassifier(n_estimators=180, learning_rate=0.05, max_depth=3, subsample=0.8, min_samples_leaf=10, random_state=seed),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=15, l2_regularization=1.0, random_state=seed),
        "MLPClassifier (64-32)": MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.5, max_iter=400, early_stopping=True, validation_fraction=0.15, random_state=seed),
        "SoftVoting (4 models)": VotingClassifier(
            estimators=[
                ("gb", GradientBoostingClassifier(n_estimators=180, learning_rate=0.05, max_depth=3, subsample=0.8, min_samples_leaf=10, random_state=seed)),
                ("rf", RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=4, class_weight="balanced_subsample", random_state=seed, n_jobs=1)),
                ("et", ExtraTreesClassifier(n_estimators=300, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=1)),
                ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.5, max_iter=400, early_stopping=True, random_state=seed)),
            ],
            voting="soft",
            weights=(2, 1, 1, 1),
        ),
    }

    experiments_log = []
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", prep), ("model", clf)])
        cv_auc = float(cross_val_score(pipe, X_tr_fe, y_train, cv=cv, scoring="roc_auc").mean())
        pipe.fit(X_tr_fe, y_train)
        probs = pipe.predict_proba(X_te_fe)[:, 1]
        preds = (probs >= 0.5).astype(int)
        experiments_log.append({
            "model_name": name,
            "cv_roc_auc": round(cv_auc, 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        })

    res = run_ensemble_experiment(EnsembleInput(X_train, y_train, X_test, y_test, seed))
    output = {
        "random_seed": seed,
        "split": {"train_size": int(len(X_train)), "test_size": int(len(X_test)), "stratified": True},
        "selected_model": {
            "model_name": res.model_name,
            "roc_auc": round(res.roc_auc, 4),
            "accuracy": round(res.accuracy, 4),
            "precision": round(res.precision, 4),
            "recall": round(res.recall, 4),
            "f1": round(res.f1, 4),
        },
        "all_experiments": experiments_log,
    }
    Path("experiment_results.json").write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _run_all_experiments_and_save()
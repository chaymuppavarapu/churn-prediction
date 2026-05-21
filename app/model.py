from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from app.data import FEATURE_COLUMNS, load_training_dataset, preprocess_data, transform_single_user
try:
    import shap

    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False


ARTIFACT_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACT_DIR, "churn_model.pkl")
SCALER_PATH = os.path.join(ARTIFACT_DIR, "scaler.pkl")
META_PATH = os.path.join(ARTIFACT_DIR, "model_metrics.json")


@dataclass
class ModelBundle:
    model: object
    scaler: object
    metrics: Dict[str, float]
    feature_importance: Dict[str, float]


def _build_classifier(seed: int = 42):
    if HAS_XGBOOST:
        return XGBClassifier(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.07,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=seed,
        )
    return GradientBoostingClassifier(random_state=seed)


def train_and_save(seed: int = 42, data_path: str | None = None) -> ModelBundle:
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    data = load_training_dataset(seed=seed, data_path=data_path)
    bundle = preprocess_data(data, seed=seed)

    model = _build_classifier(seed=seed)
    model.fit(bundle.X_train, bundle.y_train)

    proba = model.predict_proba(bundle.X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(bundle.y_test, pred)),
        "roc_auc": float(roc_auc_score(bundle.y_test, proba)),
    }

    if hasattr(model, "feature_importances_"):
        raw_importance = model.feature_importances_
    else:
        raw_importance = np.abs(getattr(model, "coef_", np.zeros((1, len(FEATURE_COLUMNS))))[0])
    feature_importance = {
        feature: float(importance)
        for feature, importance in sorted(
            zip(FEATURE_COLUMNS, raw_importance), key=lambda x: x[1], reverse=True
        )
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(bundle.scaler, f)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "feature_importance": feature_importance}, f, indent=2)

    return ModelBundle(
        model=model,
        scaler=bundle.scaler,
        metrics=metrics,
        feature_importance=feature_importance,
    )


def load_or_train() -> ModelBundle:
    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(META_PATH)):
        return train_and_save()

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return ModelBundle(
        model=model,
        scaler=scaler,
        metrics=meta["metrics"],
        feature_importance=meta["feature_importance"],
    )


def retrain_with_data(data_path: str | None = None, seed: int = 42) -> ModelBundle:
    """Force retraining, optionally with a real CSV dataset path."""
    return train_and_save(seed=seed, data_path=data_path)


def predict_churn_probability(model_bundle: ModelBundle, user_row: dict) -> float:
    scaled = transform_single_user(model_bundle.scaler, user_row)
    return float(model_bundle.model.predict_proba(scaled)[0][1])


def top_factors(model_bundle: ModelBundle, top_k: int = 3) -> List[str]:
    return list(model_bundle.feature_importance.keys())[:top_k]


def local_factor_contributions(
    model_bundle: ModelBundle, user_row: dict, top_k: int = 3
) -> List[Tuple[str, float]]:
    """
    Return top local contributors for a single prediction.
    Uses SHAP when available; falls back to scaled-value * global importance.
    """
    scaled = transform_single_user(model_bundle.scaler, user_row)

    if HAS_SHAP:
        try:
            explainer = shap.TreeExplainer(model_bundle.model)
            shap_values = explainer.shap_values(scaled)
            if isinstance(shap_values, list):
                values = np.asarray(shap_values[1][0], dtype=float)
            else:
                values = np.asarray(shap_values[0], dtype=float)
            ranked = sorted(
                zip(FEATURE_COLUMNS, values), key=lambda x: abs(x[1]), reverse=True
            )
            return [(feature, float(score)) for feature, score in ranked[:top_k]]
        except Exception:
            pass

    # Fallback if SHAP fails or is unavailable.
    importance_by_feature = model_bundle.feature_importance
    proxy_scores = []
    for idx, feature in enumerate(FEATURE_COLUMNS):
        proxy = float(scaled[0][idx]) * float(importance_by_feature.get(feature, 0.0))
        proxy_scores.append((feature, proxy))
    ranked = sorted(proxy_scores, key=lambda x: abs(x[1]), reverse=True)
    return ranked[:top_k]

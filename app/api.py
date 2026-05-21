from __future__ import annotations

from typing import Dict, List

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.model import (
    load_or_train,
    local_factor_contributions,
    predict_churn_probability,
    retrain_with_data,
    top_factors,
)
from app.rag import ChurnRAG, default_churn_patterns


class UserFeatures(BaseModel):
    user_id: str = Field(..., examples=["123"])
    session_count: int
    last_active_days: int
    avg_session_time: float
    purchase_frequency: float
    support_tickets: int


class PredictionResponse(BaseModel):
    user_id: str
    churn_probability: float
    risk_level: str
    explanation: str
    key_factors: List[str]


class RetrainRequest(BaseModel):
    data_path: str | None = None
    seed: int = 42


app = FastAPI(title="Churn Prediction + RAG API", version="1.0.0")
model_bundle = load_or_train()
rag_engine = ChurnRAG(default_churn_patterns())


def risk_from_probability(prob: float) -> str:
    if prob >= 0.75:
        return "HIGH"
    if prob >= 0.45:
        return "MEDIUM"
    return "LOW"


def _factor_phrase(feature: str, value: float, contribution: float) -> str:
    direction = "high" if contribution >= 0 else "low"
    if feature == "last_active_days":
        return f"{direction} inactivity"
    if feature == "session_count":
        return f"{direction} session count"
    if feature == "avg_session_time":
        return f"{direction} average session time"
    if feature == "purchase_frequency":
        return f"{direction} purchase frequency"
    if feature == "support_tickets":
        return f"{direction} support ticket volume"
    _ = value
    return f"{direction} {feature}"


@app.get("/health")
def health() -> Dict:
    return {"status": "ok", "model_metrics": model_bundle.metrics}


@app.post("/predict")
def predict(payload: UserFeatures) -> Dict:
    data = payload.model_dump()
    prob = predict_churn_probability(model_bundle, data)
    return {
        "user_id": payload.user_id,
        "churn_probability": round(prob, 4),
        "risk_level": risk_from_probability(prob),
        "key_factors": top_factors(model_bundle, top_k=3),
    }


@app.post("/explain", response_model=PredictionResponse)
def explain(payload: UserFeatures) -> PredictionResponse:
    data = payload.model_dump()
    prob = predict_churn_probability(model_bundle, data)
    local_factors = local_factor_contributions(model_bundle, data, top_k=3)
    factors = [_factor_phrase(name, data[name], contrib) for name, contrib in local_factors]
    explanation, _retrieved = rag_engine.explain_with_rag(
        user_payload=data,
        churn_probability=prob,
        key_factors=factors,
        top_k=3,
    )
    return PredictionResponse(
        user_id=payload.user_id,
        churn_probability=round(prob, 4),
        risk_level=risk_from_probability(prob),
        explanation=explanation,
        key_factors=factors,
    )


@app.get("/insights")
def insights() -> Dict:
    sorted_importance = sorted(
        model_bundle.feature_importance.items(), key=lambda x: x[1], reverse=True
    )
    return {
        "top_churn_factors": [
            {"feature": feature, "importance": round(float(score), 4)}
            for feature, score in sorted_importance[:5]
        ],
        "model_metrics": model_bundle.metrics,
    }


@app.post("/retrain")
def retrain(payload: RetrainRequest) -> Dict:
    global model_bundle
    model_bundle = retrain_with_data(data_path=payload.data_path, seed=payload.seed)
    return {
        "status": "retrained",
        "model_metrics": model_bundle.metrics,
        "top_churn_factors": top_factors(model_bundle, top_k=5),
        "data_path": payload.data_path or "CHURN_DATA_PATH (env) or synthetic fallback",
    }

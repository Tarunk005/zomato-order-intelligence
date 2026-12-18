"""FastAPI service for the Order Intelligence Platform.

Run locally:  PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
Both saved pipelines start with FunctionTransformer(build_features, kw_args={"freq_counts": ...}), so serving
calls exactly the training feature code with the training-set frequency counts (no training-serving skew).
"""
import json
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from mlops.monitoring import Monitor, Timer
from src.features import CAT_FEATURES, NUM_FEATURES, RAW_INPUTS, sha256_file

STATE = {}
MONITOR = Monitor()


def _version(prefix, path):
    return f"{prefix}-{sha256_file(path)[:12]}"


@asynccontextmanager
async def lifespan(app):
    # models are loaded ONCE at start-up
    STATE["eta"] = joblib.load("models/eta_pipeline.joblib")
    STATE["cancel"] = joblib.load("models/cancel_pipeline.joblib")
    STATE["threshold"] = json.load(open("models/cancel_threshold.json"))
    try:
        STATE["eta_meta"] = json.load(open("models/eta_meta.json"))
    except FileNotFoundError:
        STATE["eta_meta"] = {}
    STATE["eta_version"] = _version("eta", "models/eta_pipeline.joblib")
    STATE["cancel_version"] = _version("cancel", "models/cancel_pipeline.joblib")
    for name in ("eta", "cancel"):
        assert STATE[name].steps[0][0] == "features", "pipeline must start with build_features"
    yield
    STATE.clear()


app = FastAPI(title="Order Intelligence API", version="1.0.0", lifespan=lifespan)


class OrderRequest(BaseModel):
    """Inputs known when the order is placed (prep_time_min is excluded by the leakage register)."""
    model_config = ConfigDict(extra="forbid")
    restaurant_id: int = Field(ge=1, le=240)
    order_ts: str = Field(min_length=10, max_length=25, description="e.g. 2026-03-14 20:15")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0, le=100000)
    distance_km: float = Field(gt=0, le=50)
    rider_load: int = Field(ge=0, le=20)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=1000)


def _frame(req):
    df = pd.DataFrame([req.model_dump()])
    try:
        pd.to_datetime(df["order_ts"])
    except Exception:
        raise HTTPException(status_code=422, detail="order_ts is not a valid timestamp")
    return df[RAW_INPUTS]


@app.get("/")
def root():
    return {"message": "Welcome to the Order Intelligence API. See /docs, /health and /info."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    from app.llm import MODEL_NAME
    from app.retrieval import EMBED_MODEL, RERANK_MODEL
    return {"models": {
        "eta": {"name": type(STATE["eta"][-1]).__name__, "version": STATE["eta_version"], "target": "delivery_time_min"},
        "cancel_risk": {"name": type(STATE["cancel"][-1]).__name__, "version": STATE["cancel_version"],
                        "threshold": STATE["threshold"]["threshold"]},
        "support_assistant": {"llm": MODEL_NAME, "embedding": EMBED_MODEL, "reranker": RERANK_MODEL}},
        "raw_inputs": RAW_INPUTS, "features": {"numeric": NUM_FEATURES, "categorical": CAT_FEATURES},
        "excluded_inputs": ["prep_time_min", "refund_issued", "delivery_time_min", "cancelled", "order_id", "customer_id"]}


@app.get("/metrics")
def metrics():
    return MONITOR.snapshot()


@app.post("/predict/eta")
def predict_eta(req: OrderRequest):
    try:
        with Timer() as t:
            eta = float(STATE["eta"].predict(_frame(req))[0])
    except HTTPException:
        raise
    except Exception:
        MONITOR.error()
        raise
    MONITOR.record("/predict/eta", STATE["eta_version"], round(eta, 3),
                   STATE["eta_meta"].get("val_residual_sd"), t.ms)
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(req: OrderRequest):
    try:
        with Timer() as t:
            p = float(STATE["cancel"].predict_proba(_frame(req))[0, 1])
            thr = float(STATE["threshold"]["threshold"])
            flag = int(p >= thr)
    except HTTPException:
        raise
    except Exception:
        MONITOR.error()
        raise
    MONITOR.record("/predict/cancel-risk", STATE["cancel_version"], flag, round(max(p, 1 - p), 4), t.ms, flag=flag)
    return {"cancel_probability": p, "flag": flag, "threshold": thr, "model_version": STATE["cancel_version"]}


@app.post("/support/ask")
def support_ask(req: AskRequest):
    from app.assistant import REFUSAL, answer
    from guardrails.input_guard import check_injection, harm_policy
    from guardrails.output_guard import guard_output
    with Timer() as t:
        guard = {}
        cat, action, msg = harm_policy(req.question)
        guard["harm"] = {"category": cat, "action": action}
        if action != "allow":
            out = {"answer": msg, "refused": True, "sources": []}
        else:
            inj = check_injection(req.question)
            guard["injection"] = {"level1": inj["level1"], "level2": inj["level2"], "blocked": inj["blocked"]}
            if inj["blocked"]:
                out = {"answer": REFUSAL, "refused": True, "sources": []}
            else:
                try:
                    a = answer(req.question)
                    guard["similarity_threshold"] = {"top_similarity": round(a["top_similarity"], 4),
                                                     "refused": a["refused"]}
                except Exception as exc:  # e.g. Chroma store or models absent inside the container
                    MONITOR.error()
                    a = {"answer": REFUSAL, "refused": True, "sources": []}
                    guard["similarity_threshold"] = {"error": type(exc).__name__, "refused": True}
                clean, acts = guard_output(a["answer"])
                guard["output"] = acts
                out = {"answer": clean, "refused": a["refused"], "sources": a["sources"]}
    MONITOR.record("/support/ask", "assistant-v1", "refused" if out["refused"] else "answered",
                   guard.get("similarity_threshold", {}).get("top_similarity"), t.ms)
    return {**out, "guardrails": guard}

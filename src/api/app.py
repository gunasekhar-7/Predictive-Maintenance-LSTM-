"""FastAPI inference API for RUL prediction.

Endpoints:
- GET /health         - liveness/readiness
- GET /model-info     - architecture, window, metrics
- POST /predict       - accepts a window of sensor readings, returns predicted RUL
- POST /predict/batch - batch inference for multiple engines
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, AsyncIterator, Optional

import joblib
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.config import load_config

logger = logging.getLogger("rul-api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load model artifacts and configurations into application state."""
    model_dir = Path("models")
    processed_dir = Path("data/processed")
    meta_path = model_dir / "model_meta.json"
    scaler_path = model_dir / "scaler.pkl" if (model_dir / "scaler.pkl").exists() else processed_dir / "scaler.pkl"
    columns_path = (
        model_dir / "feature_columns.json"
        if (model_dir / "feature_columns.json").exists()
        else processed_dir / "feature_columns.json"
    )

    meta: dict[str, Any] = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)

    window_length = int(meta.get("window_length", 30))
    rul_cap = int(meta.get("rul_cap", 125))

    # Load TorchExport / TorchScript model (torch.export.load avoids deprecated torch.jit.load warning)
    scripted_path = model_dir / "best_model_scripted.pt"
    meta_path = model_dir / "model_meta.json"
    model: Any = None
    if scripted_path.exists():
        # Prefer torch.export.load (no deprecation warning); fall back to torch.jit.load
        try:
            model = torch.export.load(str(scripted_path))
            # torch.export.load returns an ExportedProgram; extract the module
            if hasattr(model, "module"):
                model = model.module
            elif hasattr(model, "graphs"):
                model = model.graphs[0]
            model.eval()
            logger.info("Loaded TorchExport model from %s", scripted_path)
        except Exception:
            # Fall back to torch.jit.load for existing ScriptModule artifacts
            model = torch.jit.load(str(scripted_path), map_location="cpu")
            model.eval()
            logger.info("Loaded TorchScript model from %s (fallback)", scripted_path)
    elif meta_path.exists():
        logger.warning(
            "TorchScript model not found; falling back to state_dict loading."
        )
        # Load model architecture and state dict
        from src.models.lstm_model import build_model
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        input_size = int(meta.get("input_size", 14))
        cfg = load_config("configs/config.yaml")
        model = build_model(cfg, input_size=input_size).to("cpu")
        state_dict_path = model_dir / "best_model.pt"
        if state_dict_path.exists():
            model.load_state_dict(torch.load(str(state_dict_path), map_location="cpu"))
            logger.info("Loaded model state dict from %s", state_dict_path)
        else:
            logger.warning("No best_model.pt found; using randomly initialized model.")
    else:
        logger.warning(
            "No model artifact found at %s; /predict will error until a model is trained.", model_dir
        )

    # Load scaler and feature columns
    scaler: Any = None
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
        logger.info("Loaded scaler from %s", scaler_path)

    feature_columns: list[str] = []
    if columns_path.exists():
        with open(columns_path, "r", encoding="utf-8") as fh:
            feature_columns = json.load(fh)
        logger.info("Loaded %s feature columns", len(feature_columns))

    alert_threshold = 30.0
    try:
        config = load_config("configs/config.yaml")
        alert_threshold = float(config.deployment.rul_alert_threshold)
    except Exception:
        logger.warning("Could not load config; using default alert threshold %.1f", alert_threshold)

    app.state.model = model
    app.state.scaler = scaler
    app.state.feature_columns = feature_columns
    app.state.window_length = window_length
    app.state.model_meta = meta
    app.state.alert_threshold = alert_threshold
    app.state.rul_cap = rul_cap

    logger.info(
        "Startup complete. window=%d alert_threshold=%.1f rul_cap=%d",
        window_length,
        alert_threshold,
        rul_cap,
    )
    yield


app = FastAPI(
    title="Predictive Maintenance RUL API",
    description="Remaining Useful Life prediction for turbofan engines (LSTM).",
    version="0.1.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    readings: Annotated[
        list[list[float]],
        Field(
            min_length=1,
            max_length=2000,
            description="List of sensor reading vectors, one per cycle, ordered oldest->newest. "
            "Each vector must match the model's feature column order.",
        ),
    ]
    feature_columns: Optional[list[str]] = Field(
        None, description="Optional override of feature column order (must match scaler)."
    )


class PredictResponse(BaseModel):
    predicted_rul: float = Field(..., description="Predicted Remaining Useful Life in cycles.")
    rul_capped: bool = Field(..., description="Whether the training label was capped at RUL cap.")
    window_length: int
    alert: bool = Field(..., description="True if predicted RUL below the alert threshold.")
    alert_threshold: float


class BatchPredictRequest(BaseModel):
    engines: list[PredictRequest] = Field(..., description="List of engine prediction requests.")


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]


class ModelInfo(BaseModel):
    architecture: str
    input_size: int
    window_length: int
    feature_columns: list[str]
    best_val_rmse: Optional[float] = None


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": getattr(request.app.state, "model", None) is not None,
        "scaler_loaded": getattr(request.app.state, "scaler", None) is not None,
        "window_length": getattr(request.app.state, "window_length", 30),
    }


@app.get("/model-info", response_model=ModelInfo)
def model_info(request: Request) -> ModelInfo:
    meta = getattr(request.app.state, "model_meta", {})
    if not meta:
        raise HTTPException(status_code=503, detail="Model metadata not loaded.")
    feature_columns = getattr(request.app.state, "feature_columns", [])
    window_length = getattr(request.app.state, "window_length", 30)
    return ModelInfo(
        architecture=meta.get("architecture", "unknown"),
        input_size=int(meta.get("input_size", len(feature_columns))),
        window_length=window_length,
        feature_columns=feature_columns,
        best_val_rmse=meta.get("best_val_rmse"),
    )


def _predict_single(
    req: PredictRequest,
    model: torch.jit.ScriptModule,
    scaler: Any,
    expected_features: list[str],
    window: int,
    rul_cap: int,
    alert_threshold: float,
) -> PredictResponse:
    feature_cols = req.feature_columns or expected_features
    if not feature_cols:
        raise HTTPException(status_code=500, detail="Feature columns not configured.")

    readings = np.array(req.readings, dtype=float)
    if readings.ndim != 2 or readings.shape[1] != len(feature_cols):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Expected readings shape (n_cycles, {len(feature_cols)}), "
                f"got {readings.shape}."
            ),
        )

    # 1. Scale raw readings first using fitted scaler
    if scaler is not None:
        readings = scaler.transform(readings)

    # 2. Pad short sequences with zero (representing feature mean in standardized space)
    n_cycles = readings.shape[0]
    if n_cycles < window:
        pad = np.zeros((window - n_cycles, readings.shape[1]), dtype=float)
        readings = np.vstack([pad, readings])
    else:
        readings = readings[-window:]

    x = torch.from_numpy(readings.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        pred = model(x).cpu().numpy().squeeze()
    predicted_rul = float(pred)

    # Guard against negative values or out-of-distribution extremes
    # Clamp to the training RUL cap (the model was trained on capped labels)
    predicted_rul = float(max(0.0, min(predicted_rul, float(rul_cap))))
    alert = predicted_rul < alert_threshold

    return PredictResponse(
        predicted_rul=round(predicted_rul, 2),
        rul_capped=False,
        window_length=window,
        alert=alert,
        alert_threshold=alert_threshold,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request) -> PredictResponse:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train and export a model first.")

    scaler = getattr(request.app.state, "scaler", None)
    expected_features = getattr(request.app.state, "feature_columns", [])
    window = getattr(request.app.state, "window_length", 30)
    rul_cap = getattr(request.app.state, "rul_cap", 125)
    alert_threshold = getattr(request.app.state, "alert_threshold", 30.0)

    return _predict_single(
        req, model, scaler, expected_features, window, rul_cap, alert_threshold
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(batch_req: BatchPredictRequest, request: Request) -> BatchPredictResponse:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train and export a model first.")

    scaler = getattr(request.app.state, "scaler", None)
    expected_features = getattr(request.app.state, "feature_columns", [])
    window = getattr(request.app.state, "window_length", 30)
    rul_cap = getattr(request.app.state, "rul_cap", 125)
    alert_threshold = getattr(request.app.state, "alert_threshold", 30.0)

    results = [
        _predict_single(req, model, scaler, expected_features, window, rul_cap, alert_threshold)
        for req in batch_req.engines
    ]
    return BatchPredictResponse(predictions=results)

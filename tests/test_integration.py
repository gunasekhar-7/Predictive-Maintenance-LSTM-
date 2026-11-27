"""Integration test suite for predictive maintenance ML pipeline and API."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient

from src.api.app import app
from src.config import load_config
from src.data.loader import (
    DataCleaner,
    Normalizer,
    ProcessedData,
    build_dataset_splits,
)
from src.features.rolling import RollingFeatures
from src.models.baseline import BaselineTrainer
from src.models.lstm_model import CNNLSTM


def test_cnn_lstm_bidirectional_forward_pass() -> None:
    """Ensure CNNLSTM handles bidirectional RNN without dimension mismatch in head."""
    model = CNNLSTM(
        input_size=10,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
        bidirectional=True,
        attention=True,
    )
    # Batch=4, Sequence length=30, Features=10
    x = torch.randn(4, 30, 10)
    out = model(x)
    assert out.shape == (4, 1), f"Expected (4, 1), got {out.shape}"


def test_rolling_features_shuffled_index_invariance() -> None:
    """Verify RollingFeatures aligns output cleanly even when input rows are shuffled."""
    n_engines = 2
    n_cycles = 25
    rows = [
        {
            "unit_number": eng,
            "time_in_cycles": cyc,
            "sensor_1": float(cyc * 2 + eng),
            "rul_capped": float(100 - cyc),
        }
        for eng in range(1, n_engines + 1)
        for cyc in range(1, n_cycles + 1)
    ]
    df_ordered = pd.DataFrame(rows)
    # Randomly shuffle dataframe
    df_shuffled = df_ordered.sample(frac=1.0, random_state=42)

    featurizer = RollingFeatures(windows=[5], stats=["mean", "min"])
    featurizer.fit(df_ordered)
    out = featurizer.transform(df_shuffled)

    # Must be sorted by unit_number and time_in_cycles
    assert (out["unit_number"].values == df_ordered["unit_number"].values).all()
    assert (out["time_in_cycles"].values == df_ordered["time_in_cycles"].values).all()
    assert (out["rul_capped"].values == df_ordered["rul_capped"].values).all()
    # Sensor 1 rolling mean for engine 1 at cycle 1 is sensor_1 itself
    assert abs(out.loc[0, "sensor_1_w5_mean"] - 3.0) < 1e-4


def test_baseline_training_non_zero_targets() -> None:
    """Verify that baseline training trains on full trajectories and does not collapse to zero."""
    n_cycles = 50
    # Simulate an engine run-to-failure trajectory
    rows = []
    for eng in range(1, 6):
        for cyc in range(1, n_cycles + 1):
            rul = float(n_cycles - cyc)
            rows.append(
                {
                    "unit_number": eng,
                    "time_in_cycles": cyc,
                    "sensor_1": float(cyc * 0.5 + np.random.normal(0, 0.1)),
                    "rul_capped": min(rul, 40.0),
                }
            )
    df = pd.DataFrame(rows)

    cleaner = DataCleaner(rul_cap=40)
    cleaner.fit(df)
    df_clean = cleaner.transform(df)

    normalizer = Normalizer(scaler_type="standard")
    normalizer.fit(df_clean, cleaner.feature_columns_)
    df_norm = normalizer.transform(df_clean)

    rul_test = pd.Series([15.0, 20.0], index=[1, 2])
    config = load_config("configs/config.yaml")

    processed = ProcessedData(
        train=df_norm,
        test=df_norm,
        rul_test=rul_test,
        feature_columns=cleaner.feature_columns_,
        scaler=normalizer.scaler_,
        config=config,
    )

    X_train, X_test, y_train, y_test = build_dataset_splits(processed)

    # y_train must NOT be all zeros!
    assert y_train.mean() > 5.0, "y_train target collapsed to near-zero!"
    assert y_train.var() > 1.0, "y_train has insufficient target variance!"

    trainer = BaselineTrainer(random_state=42)
    pipeline = trainer.fit(
        X_train,
        y_train,
        groups=processed.train["unit_number"],
        model_name="random_forest",
        n_iter=2,
        cv=2,
    )
    preds = pipeline.predict(X_test)
    assert len(preds) == len(X_test)
    assert (preds > 0.0).any(), "Model predictions must not be all zero!"


def test_api_health_and_predict_flow() -> None:
    """Test FastAPI application endpoints including short sequence padding and batching."""
    with TestClient(app) as client:
        # Test /health
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"

        # Setup test model and feature columns in app.state for predictable test execution
        class DummyModel(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.tensor([[42.5]], dtype=torch.float32)

        dummy = DummyModel()
        scripted = torch.jit.trace(dummy, torch.randn(1, 30, 2))
        client.app.state.model = scripted
        client.app.state.scaler = None
        client.app.state.feature_columns = ["sensor_1", "sensor_2"]
        client.app.state.window_length = 30
        client.app.state.rul_cap = 125
        client.app.state.alert_threshold = 30.0

        # Test single predict with a short sequence (5 cycles < 30 window, tests zero-mean padding)
        short_readings = [[10.0, 20.0] for _ in range(5)]
        pred_resp = client.post(
            "/predict",
            json={"readings": short_readings, "feature_columns": ["sensor_1", "sensor_2"]},
        )
        assert pred_resp.status_code == 200
        pred_json = pred_resp.json()
        assert "predicted_rul" in pred_json
        assert pred_json["predicted_rul"] >= 0.0
        assert pred_json["window_length"] == 30

        # Test batch predict
        batch_resp = client.post(
            "/predict/batch",
            json={
                "engines": [
                    {"readings": short_readings},
                    {"readings": [[15.0, 25.0] for _ in range(30)]},
                ]
            },
        )
        assert batch_resp.status_code == 200
        batch_json = batch_resp.json()
        assert len(batch_json["predictions"]) == 2

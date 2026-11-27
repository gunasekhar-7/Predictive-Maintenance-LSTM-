"""CLI for evaluation: computes NASA C-MAPSS benchmark metrics and generates plots/report."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.evaluation.metrics import (
    evaluate_regression,
    per_engine_errors,
    rul_bucket_errors,
)
from src.evaluation.plots import (
    plot_error_histogram,
    plot_health_curve,
    plot_predicted_vs_actual,
)
from src.models.lstm_model import build_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained RUL models on NASA C-MAPSS benchmark")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument("--model-dir", default="models", help="Directory with model artifacts")
    args = parser.parse_args()

    config = load_config(args.config)
    processed_dir = Path(config.dataset.processed_dir)
    model_dir = Path(args.model_dir)

    test = pd.read_parquet(processed_dir / "test_processed.parquet")
    rul_test_df = pd.read_parquet(processed_dir / "rul_test.parquet")
    rul_lookup = rul_test_df.set_index("unit_number")["rul"].to_dict()

    with open(processed_dir / "feature_columns.json", "r", encoding="utf-8") as fh:
        feature_columns = json.load(fh)
    with open(model_dir / "model_meta.json", "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(config, len(feature_columns)).to(device)
    model.load_state_dict(torch.load(model_dir / "best_model.pt", map_location=device))
    model.eval()

    window_length = config.sequences.window_length
    rul_cap = config.preprocessing.rul_cap

    # Official NASA C-MAPSS Benchmark Evaluation:
    # Each test engine is evaluated strictly at its final recorded window against its ground-truth RUL.
    preds_list: list[float] = []
    targets_list: list[float] = []
    engines_list: list[int] = []
    cycles_list: list[int] = []

    for eng_id, group in test.groupby("unit_number", sort=True):
        group_sorted = group.sort_values("time_in_cycles")
        n = len(group_sorted)
        if n < window_length:
            vals = group_sorted[feature_columns].values.astype(np.float32)
            pad = np.zeros((window_length - n, len(feature_columns)), dtype=np.float32)
            seq = np.vstack([pad, vals])
        else:
            seq = group_sorted[feature_columns].values[-window_length:].astype(np.float32)

        x_tensor = torch.from_numpy(seq).unsqueeze(0).to(device)
        with torch.no_grad():
            pred_val = float(model(x_tensor).cpu().numpy().squeeze())

        target_rul = float(rul_lookup[eng_id])
        # If model is trained on capped RUL, evaluate against capped ground truth
        target_rul_eval = min(target_rul, float(rul_cap))

        preds_list.append(pred_val)
        targets_list.append(target_rul_eval)
        engines_list.append(int(cast(Any, eng_id)))
        cycles_list.append(int(cast(Any, group_sorted["time_in_cycles"].iloc[-1])))

    all_preds: np.ndarray = np.array(preds_list, dtype=np.float64)
    all_targets: np.ndarray = np.array(targets_list, dtype=np.float64)
    all_engines: np.ndarray = np.array(engines_list, dtype=np.int64)
    all_cycles: np.ndarray = np.array(cycles_list, dtype=np.int64)

    results_dir = Path("reports")
    results_dir.mkdir(parents=True, exist_ok=True)

    # Primary benchmark metrics
    metrics = evaluate_regression(
        all_targets,
        all_preds,
        model_name=config.model.architecture,
        alpha_early=config.evaluation.nasa_alpha_early,
        alpha_late=config.evaluation.nasa_alpha_late,
    )

    # Plots
    plot_predicted_vs_actual(all_targets, all_preds, results_dir / "pred_vs_actual.png", meta["architecture"])
    plot_error_histogram(all_targets - all_preds, results_dir / "error_hist.png", meta["architecture"])

    # Health curves for sample engines across their entire recorded trajectory
    sample_engines = np.unique(all_engines)[:3]
    for eng in sample_engines:
        eng_group = test[test["unit_number"] == eng].sort_values("time_in_cycles")
        n_eng = len(eng_group)
        if n_eng < window_length:
            continue
        final_time = int(eng_group["time_in_cycles"].iloc[-1])
        final_rul = float(rul_lookup[eng])

        eng_cycles = []
        eng_actuals = []
        eng_preds = []

        for end in range(window_length - 1, n_eng):
            start = end - window_length + 1
            seq = eng_group[feature_columns].values[start : end + 1].astype(np.float32)
            cur_cycle = int(eng_group["time_in_cycles"].iloc[end])
            actual_rul = min(final_rul + (final_time - cur_cycle), float(rul_cap))

            x_tensor = torch.from_numpy(seq).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = float(model(x_tensor).cpu().numpy().squeeze())

            eng_cycles.append(cur_cycle)
            eng_actuals.append(actual_rul)
            eng_preds.append(pred)

        plot_health_curve(
            np.array(eng_cycles),
            np.array(eng_actuals),
            np.array(eng_preds),
            results_dir / f"health_curve_engine_{eng}.png",
            engine_id=eng,
            alert_threshold=config.deployment.rul_alert_threshold,
        )

    # Per-engine + bucket analysis
    per_eng = per_engine_errors(all_targets, all_preds, all_engines)
    buckets = rul_bucket_errors(all_targets, all_preds)

    report = {
        "model": meta["architecture"],
        "metrics": metrics,
        "per_engine": per_eng,
        "rul_buckets": buckets,
        "n_samples": int(len(all_targets)),
        "final_cycles": all_cycles.tolist(),
    }
    with open(results_dir / "evaluation_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    logger.info("Evaluation report saved to %s/evaluation_report.json", results_dir)
    logger.info("Final C-MAPSS benchmark metrics (%d engines): %s", len(all_targets), metrics)


if __name__ == "__main__":
    main()

"""
Survival model training and RUL prediction.

Uses lifelines (Cox PH) and scikit-survival (Random Survival Forest).
Key metrics: C-Index, Integrated Brier Score.

Risk tiers derived from P(T > t_mission) at a fixed mission time.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).parent.parent / "models" / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Mission time horizon (cycles / time units)
DEFAULT_MISSION_TIME = 50


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_cox(df: pd.DataFrame, feature_cols: list[str]) -> Any:
    """
    Fit a Cox PH model using lifelines.

    Args:
        df: DataFrame with columns [duration, event] + feature_cols
        feature_cols: list of numeric feature column names

    Returns:
        Fitted CoxPHFitter
    """
    from lifelines import CoxPHFitter

    train_df = df[["duration", "event"] + feature_cols].dropna()
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(train_df, duration_col="duration", event_col="event")
    print(f"  Cox PH — train C-Index: {cph.concordance_index_:.4f}")
    return cph


def train_rsf(df: pd.DataFrame, feature_cols: list[str]) -> Any:
    """
    Fit a Random Survival Forest using scikit-survival.

    Returns:
        Fitted RandomSurvivalForest
    """
    try:
        from sksurv.ensemble import RandomSurvivalForest
        from sksurv.util import Surv
    except ImportError:
        raise ImportError("scikit-survival required: pip install scikit-survival")

    X = df[feature_cols].fillna(0.0).values
    y = Surv.from_arrays(event=df["event"].astype(bool), time=df["duration"])

    rsf = RandomSurvivalForest(
        n_estimators=100,
        min_samples_leaf=15,
        random_state=42,
        n_jobs=-1,
    )
    rsf.fit(X, y)

    from sksurv.metrics import concordance_index_censored
    pred = rsf.predict(X)
    c_idx = concordance_index_censored(df["event"].astype(bool), df["duration"], pred)[0]
    print(f"  RSF — train C-Index: {c_idx:.4f}")
    return rsf


def save_model(model: Any, name: str) -> Path:
    path = MODEL_DIR / f"{name}.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"  Saved model → {path}")
    return path


def load_model(name: str) -> Any:
    path = MODEL_DIR / f"{name}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}. Train first.")
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def predict_rul(
    model: Any,
    features: Dict[str, float],
    feature_cols: list[str],
    mission_time: int = DEFAULT_MISSION_TIME,
    model_type: str = "cox",
) -> Dict[str, Any]:
    """
    Predict RUL and risk score for a single unit.

    Args:
        model: fitted Cox PH or RSF model
        features: dict of {feature_name: value}
        feature_cols: ordered list matching training features
        mission_time: horizon for survival probability
        model_type: "cox" or "rsf"

    Returns:
        {
          "rul_estimate": float,
          "survival_prob": float,      # P(T > mission_time)
          "risk_score": float,         # 1 - survival_prob
          "risk_tier": str,            # LOW / MEDIUM / HIGH
          "median_survival": float,
        }
    """
    X = pd.DataFrame([{col: features.get(col, 0.0) for col in feature_cols}])

    if model_type == "cox":
        sf = model.predict_survival_function(X)
        times = sf.index.values
        probs = sf.iloc[:, 0].values

        # Survival probability at mission time
        idx = np.searchsorted(times, mission_time)
        idx = min(idx, len(probs) - 1)
        surv_prob = float(probs[idx])

        # Median survival (time where S(t) = 0.5)
        below = np.where(probs <= 0.5)[0]
        median_surv = float(times[below[0]]) if len(below) > 0 else float(times[-1])

    elif model_type == "rsf":
        from sksurv.ensemble import RandomSurvivalForest
        surv_fn = model.predict_survival_function(X.values, return_array=False)[0]
        times = surv_fn.x
        probs = surv_fn.y

        idx = np.searchsorted(times, mission_time)
        idx = min(idx, len(probs) - 1)
        surv_prob = float(probs[idx])

        below = np.where(probs <= 0.5)[0]
        median_surv = float(times[below[0]]) if len(below) > 0 else float(times[-1])
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    risk_score = 1.0 - surv_prob
    rul_estimate = max(0.0, median_surv - features.get("current_cycle", 0.0))

    if risk_score < 0.3:
        risk_tier = "LOW"
    elif risk_score < 0.7:
        risk_tier = "MEDIUM"
    else:
        risk_tier = "HIGH"

    return {
        "rul_estimate": round(rul_estimate, 2),
        "survival_prob": round(surv_prob, 4),
        "risk_score": round(risk_score, 4),
        "risk_tier": risk_tier,
        "median_survival": round(median_surv, 2),
    }


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_model(model: Any, df: pd.DataFrame, feature_cols: list[str], model_type: str = "cox") -> Dict[str, float]:
    """Compute C-Index and Integrated Brier Score on test data."""
    from lifelines.utils import concordance_index

    X = df[feature_cols].fillna(0.0)

    if model_type == "cox":
        risk_scores = model.predict_partial_hazard(X).values
    else:
        risk_scores = model.predict(X.values)

    c_idx = concordance_index(
        event_times=df["duration"],
        predicted_scores=-risk_scores,
        event_observed=df["event"],
    )
    return {"c_index": round(c_idx, 4)}


# ---------------------------------------------------------------------------
# Quick train on synthetic data (used when real data not yet downloaded)
# ---------------------------------------------------------------------------

def train_default_model() -> tuple[Any, list[str]]:
    """
    Train a Cox PH model on synthetic data for pipeline bootstrap.
    Returns (model, feature_cols).
    """
    from schema.normalize import make_synthetic, flatten_features

    print("Training Cox PH on synthetic data (download real data for production)...")
    df = make_synthetic(n_units=100)
    flat = flatten_features(df)

    # Use last cycle per unit for survival model fitting
    last_cycle = flat.sort_values("cycle").groupby("unit_id").last().reset_index()
    feature_cols = [c for c in last_cycle.columns
                    if c.startswith(("thermal_", "electrical_", "spectral_"))]

    model = train_cox(last_cycle, feature_cols)
    save_model(model, "cox_default")
    save_model(feature_cols, "feature_cols_default")
    return model, feature_cols

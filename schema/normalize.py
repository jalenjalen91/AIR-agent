"""
Schema normalization — aligns raw NASA/CALCE datasets into the
unit/lot-centric, time-aligned schema from CLAUDE_reliability_section.md.

Output schema per record:
{
  unit_id, lot_id, cycle, event, duration,
  thermal_features, electrical_features, spectral_features,
  risk_tier, failure_mode
}
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent.parent / "data"


# ---------------------------------------------------------------------------
# CMAPSS (train_FD00{1-4}.txt + RUL_FD00{1-4}.txt)
# ---------------------------------------------------------------------------

CMAPSS_SENSOR_COLS = [
    "sensor_1", "sensor_2", "sensor_3", "sensor_4", "sensor_5",
    "sensor_6", "sensor_7", "sensor_8", "sensor_9", "sensor_10",
    "sensor_11", "sensor_12", "sensor_13", "sensor_14", "sensor_15",
    "sensor_16", "sensor_17", "sensor_18", "sensor_19", "sensor_20",
    "sensor_21",
]

CMAPSS_THERMAL_SENSORS = ["sensor_2", "sensor_3", "sensor_4"]
CMAPSS_ELECTRICAL_SENSORS = [
    "sensor_7", "sensor_11", "sensor_12", "sensor_15",
]


def load_cmapss(subset: str = "FD001") -> pd.DataFrame:
    """
    Load a CMAPSS train split, compute RUL per cycle, and normalize schema.

    Args:
        subset: one of FD001, FD002, FD003, FD004
    """
    base = DATA_DIR / "cmapss"
    train_file = _find_file(base, f"train_{subset}.txt")
    if train_file is None:
        raise FileNotFoundError(
            f"CMAPSS train file for {subset} not found under {base}. "
            "Run download_data.py first."
        )

    cols = ["unit_id", "cycle", "op_1", "op_2", "op_3"] + CMAPSS_SENSOR_COLS
    df = pd.read_csv(train_file, sep=r"\s+", header=None, names=cols)

    # Max cycle per unit = end-of-life (event=1, run-to-failure dataset)
    max_cycle = df.groupby("unit_id")["cycle"].max().rename("max_cycle")
    df = df.join(max_cycle, on="unit_id")
    df["rul"] = df["max_cycle"] - df["cycle"]
    df["duration"] = df["max_cycle"].astype(float)
    df["event"] = 1  # all units reach failure in train set

    # Build unified schema rows
    records = []
    for _, row in df.iterrows():
        records.append({
            "unit_id": f"cmapss_{subset}_{int(row['unit_id'])}",
            "lot_id": subset,
            "cycle": int(row["cycle"]),
            "event": int(row["event"]),
            "duration": float(row["duration"]),
            "thermal_features": [float(row[s]) for s in CMAPSS_THERMAL_SENSORS],
            "electrical_features": [float(row[s]) for s in CMAPSS_ELECTRICAL_SENSORS],
            "spectral_features": [],
            "risk_tier": None,
            "failure_mode": None,
        })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# NASA Battery (B0005.csv / B0006.csv / B0007.csv etc.)
# Columns expected: cycle, type, ambient_temperature, time, Voltage_measured,
#                   Current_measured, Temperature_measured, Current_load,
#                   Voltage_load, Time
# ---------------------------------------------------------------------------

def load_battery(unit: str = "B0005") -> pd.DataFrame:
    """
    Load a single NASA battery cell and produce per-cycle schema records.
    Capacity fade below 1.4 Ah marks end-of-life (event=1).
    Right-censored cells get event=0.
    """
    base = DATA_DIR / "battery"
    csv_file = _find_file(base, f"{unit}.csv")
    if csv_file is None:
        # Also look for .mat files (original dataset format)
        mat_file = _find_file(base, f"{unit}.mat")
        if mat_file:
            return _load_battery_mat(mat_file, unit)
        raise FileNotFoundError(
            f"Battery file for unit {unit} not found under {base}."
        )

    df = pd.read_csv(csv_file)
    # Keep discharge cycles only for capacity tracking
    discharge = df[df["type"] == "discharge"].copy()
    if discharge.empty:
        discharge = df.copy()

    discharge = discharge.sort_values("cycle").reset_index(drop=True)

    # Capacity proxy: mean voltage × mean current (normalized)
    discharge["cap_proxy"] = (
        discharge["Voltage_measured"].astype(float)
        * discharge["Current_measured"].abs().astype(float)
    )

    eof_cycle = None
    for i, row in discharge.iterrows():
        # 1.4 Ah threshold proxy: detect 30% drop
        if i > 0 and row["cap_proxy"] < 0.7 * discharge.loc[0, "cap_proxy"]:
            eof_cycle = row["cycle"]
            break

    records = []
    for _, row in discharge.iterrows():
        event = 1 if (eof_cycle and row["cycle"] == eof_cycle) else 0
        duration = float(eof_cycle or discharge["cycle"].max())
        records.append({
            "unit_id": f"battery_{unit}",
            "lot_id": "NASA_battery",
            "cycle": int(row["cycle"]),
            "event": event,
            "duration": duration,
            "thermal_features": [float(row.get("Temperature_measured", 25.0))],
            "electrical_features": [
                float(row.get("Voltage_measured", 0)),
                float(row.get("Current_measured", 0)),
            ],
            "spectral_features": [],
            "risk_tier": None,
            "failure_mode": None,
        })
    return pd.DataFrame(records)


def _load_battery_mat(mat_file: Path, unit: str) -> pd.DataFrame:
    """Minimal .mat parser for NASA battery files (scipy.io.loadmat)."""
    try:
        from scipy.io import loadmat
    except ImportError:
        raise ImportError("scipy required to read .mat files: pip install scipy")

    mat = loadmat(str(mat_file), simplify_cells=True)
    # NASA battery mat structure: mat['B0005']['cycle']
    key = unit if unit in mat else list(mat.keys())[-1]
    cycles = mat[key]["cycle"]
    records = []
    for i, cyc in enumerate(cycles):
        cyc_type = str(cyc.get("type", ""))
        if "discharge" not in cyc_type.lower():
            continue
        data = cyc.get("data", {})
        voltage = np.mean(data.get("Voltage_measured", [3.7]))
        current = np.abs(np.mean(data.get("Current_measured", [0])))
        temp = np.mean(data.get("Temperature_measured", [25]))
        records.append({
            "unit_id": f"battery_{unit}",
            "lot_id": "NASA_battery",
            "cycle": i + 1,
            "event": 0,
            "duration": float(len(cycles)),
            "thermal_features": [float(temp)],
            "electrical_features": [float(voltage), float(current)],
            "spectral_features": [],
            "risk_tier": None,
            "failure_mode": None,
        })
    # Mark last cycle as failure event
    if records:
        records[-1]["event"] = 1
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# NASA IMS Bearings (1st_test / 2nd_test / 3rd_test — tab-separated csvs)
# ---------------------------------------------------------------------------

def load_bearings(test: int = 1) -> pd.DataFrame:
    """
    Load NASA IMS bearing vibration data for a run-to-failure test.
    Returns per-file (pseudo-cycle) records with RMS vibration as feature.
    """
    base = DATA_DIR / "bearings"
    test_dir = _find_dir(base, f"{test}st_test") or _find_dir(base, f"{test}nd_test")
    if test_dir is None:
        raise FileNotFoundError(
            f"Bearing test-{test} directory not found under {base}."
        )

    files = sorted(test_dir.glob("*"))
    if not files:
        raise FileNotFoundError(f"No bearing data files found in {test_dir}")

    records = []
    n = len(files)
    for cycle_idx, fpath in enumerate(files):
        try:
            df = pd.read_csv(fpath, sep="\t", header=None)
        except Exception:
            continue
        rms_vals = [float(np.sqrt(np.mean(df[col].values ** 2))) for col in df.columns]
        event = 1 if cycle_idx == n - 1 else 0
        records.append({
            "unit_id": f"bearing_test{test}",
            "lot_id": f"IMS_test{test}",
            "cycle": cycle_idx + 1,
            "event": event,
            "duration": float(n),
            "thermal_features": [],
            "electrical_features": rms_vals[:4],  # up to 4 bearing channels
            "spectral_features": [],
            "risk_tier": None,
            "failure_mode": None,
        })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Synthetic fallback — used when data not yet downloaded
# ---------------------------------------------------------------------------

def make_synthetic(n_units: int = 50, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic degradation dataset for pipeline testing.
    Follows the unified schema. Right-censors 30% of units.
    """
    rng = np.random.default_rng(seed)
    records = []
    for uid in range(n_units):
        eof = int(rng.integers(80, 200))
        censored = rng.random() < 0.3
        for cycle in range(1, eof + 1):
            deg = cycle / eof
            event = 0 if censored or cycle < eof else 1
            duration = float(eof if not censored else eof + rng.integers(10, 50))
            records.append({
                "unit_id": f"synthetic_{uid:04d}",
                "lot_id": "LOT_A" if uid < 25 else "LOT_B",
                "cycle": cycle,
                "event": event,
                "duration": duration,
                "thermal_features": [
                    float(25 + 30 * deg + rng.normal(0, 1)),
                    float(deg * 50 + rng.normal(0, 2)),
                ],
                "electrical_features": [
                    float(3.7 - 0.5 * deg + rng.normal(0, 0.02)),
                    float(0.1 + 0.3 * deg + rng.normal(0, 0.01)),
                ],
                "spectral_features": [],
                "risk_tier": None,
                "failure_mode": None,
            })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_file(base: Path, name: str) -> Optional[Path]:
    for p in base.rglob(name):
        return p
    return None


def _find_dir(base: Path, name: str) -> Optional[Path]:
    for p in base.rglob(name):
        if p.is_dir():
            return p
    return None


def flatten_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expand list columns (thermal/electrical/spectral_features) into flat
    numeric columns suitable for sklearn/lifelines.
    """
    out = df.drop(columns=["thermal_features", "electrical_features", "spectral_features"])

    def _expand(col: str, rows):
        max_len = max((len(r) for r in rows), default=0)
        for i in range(max_len):
            out[f"{col}_{i}"] = [
                r[i] if i < len(r) else np.nan for r in rows
            ]

    _expand("thermal", df["thermal_features"].tolist())
    _expand("electrical", df["electrical_features"].tolist())
    _expand("spectral", df["spectral_features"].tolist())
    return out.fillna(0.0)

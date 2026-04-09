"""
FastAPI REST API — Triage-Ready RUL Prediction Service

Endpoints:
  POST /analyze      — run full agent pipeline for a device
  GET  /health       — liveness probe
  GET  /datasets     — list downloaded datasets
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="AIR Agent — Reliability AI",
    description="Multi-modal failure analysis and RUL prediction with evidence-backed explanations.",
    version="1.0.0",
)

DATA_DIR = Path(__file__).parent.parent / "data"


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    unit_id: str = Field(..., description="Unique device identifier")
    lot_id: str = Field("UNKNOWN", description="Manufacturing lot ID")
    thermal_features: list[float] = Field(
        default_factory=list,
        description="[temp_°C, delta_T, soak_time, ...] — thermal sensor readings",
    )
    electrical_features: list[float] = Field(
        default_factory=list,
        description="[voltage, current, impedance, resistance, ...] — electrical readings",
    )
    current_cycle: int = Field(0, description="Current cycle number (age of unit)")
    mission_time: int = Field(50, description="Mission horizon in cycles")

    model_config = {
        "json_schema_extra": {
            "example": {
                "unit_id": "DUT_001",
                "lot_id": "LOT_2024_Q3",
                "thermal_features": [45.2, 12.5, 30],
                "electrical_features": [3.65, 1.2, 0.05],
                "current_cycle": 120,
                "mission_time": 50,
            }
        }
    }


class TriageResponse(BaseModel):
    unit_id: str
    risk_tier: str
    rul_estimate: Optional[float]
    survival_prob: Optional[float]
    risk_score: Optional[float]
    failure_mode: Optional[str]
    triage_action: str
    assertions_passed: Optional[bool]
    report: str
    critique_log: list[str]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "service": "AIR-agent"}


@app.get("/datasets")
def list_datasets():
    """Return the list of downloaded datasets and their sizes."""
    datasets = {}
    if DATA_DIR.exists():
        for ds_dir in DATA_DIR.iterdir():
            if ds_dir.is_dir():
                size_mb = sum(f.stat().st_size for f in ds_dir.rglob("*") if f.is_file()) / 1e6
                datasets[ds_dir.name] = {
                    "files": len(list(ds_dir.rglob("*"))),
                    "size_mb": round(size_mb, 2),
                }
    return {"data_dir": str(DATA_DIR), "datasets": datasets}


@app.post("/analyze", response_model=TriageResponse)
def analyze(request: AnalyzeRequest):
    """
    Run the full reliability AI agent pipeline for a single device.

    Internally executes:
    1. Schema normalization
    2. Survival model (Cox PH) prediction
    3. RAG retrieval from FA/SOP library
    4. Rule-gated assertions
    5. Reflexion self-check (max 2 rounds)

    Returns a triage-ready output with risk tier, RUL estimate, failure mode,
    assertion results, and a full evidence-backed report.
    """
    # Build flat features dict for the survival model
    features: Dict[str, float] = {"current_cycle": float(request.current_cycle)}
    for i, v in enumerate(request.thermal_features):
        features[f"thermal_{i}"] = float(v)
    for i, v in enumerate(request.electrical_features):
        features[f"electrical_{i}"] = float(v)

    try:
        from agent.graph import run_agent
        result = run_agent(
            unit_id=request.unit_id,
            features=features,
            lot_id=request.lot_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {e}")

    return TriageResponse(
        unit_id=result.get("unit_id", request.unit_id),
        risk_tier=result.get("risk_tier", "UNKNOWN"),
        rul_estimate=result.get("rul_estimate"),
        survival_prob=result.get("survival_prob"),
        risk_score=result.get("risk_score"),
        failure_mode=result.get("failure_mode"),
        triage_action=result.get("triage_action", "See report."),
        assertions_passed=result.get("assertions_passed"),
        report=result.get("report", ""),
        critique_log=result.get("critique_log", []),
    )


# ---------------------------------------------------------------------------
# Run directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.server:app", host="0.0.0.0", port=8000, reload=True)

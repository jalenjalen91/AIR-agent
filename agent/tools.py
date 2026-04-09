"""
Tool definitions for the reliability AI agent.
Each tool is a plain Python function; Llama decides when to call them.

Tools:
  - compute_rul_risk     -> survival model prediction
  - retrieve_fa_cases    -> RAG query over FA/SOP library
  - validate_assertions  -> rule-gated hard checks
"""

from __future__ import annotations

import json
from typing import Any, Dict


# ---------------------------------------------------------------------------
# Tool schemas (for Claude API tool_use)
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS = [
    {
        "name": "compute_rul_risk",
        "description": (
            "Run the calibrated survival model to predict Remaining Useful Life (RUL), "
            "survival probability, risk score, and risk tier for a device/unit. "
            "Pass the device's current sensor readings as features."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "unit_id": {
                    "type": "string",
                    "description": "Unique identifier for the device or unit.",
                },
                "features": {
                    "type": "object",
                    "description": (
                        "Dict of sensor readings. Common keys: "
                        "thermal_0 (°C), thermal_1 (delta_T), "
                        "electrical_0 (voltage), electrical_1 (current), "
                        "current_cycle (int)."
                    ),
                },
                "mission_time": {
                    "type": "integer",
                    "description": "Mission horizon in cycles for survival probability (default 50).",
                },
            },
            "required": ["unit_id", "features"],
        },
    },
    {
        "name": "retrieve_fa_cases",
        "description": (
            "Retrieve the most relevant Failure Analysis (FA) cases, SOPs, and "
            "known failure mode descriptions from the RAG library (ChromaDB). "
            "Use specific technical queries, e.g. 'solder fatigue thermal cycling resistance increase'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Technical query describing the observed failure symptoms or failure mode.",
                },
                "k": {
                    "type": "integer",
                    "description": "Number of documents to retrieve (default 5).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "validate_assertions",
        "description": (
            "Apply rule-gated hard assertions to validate the analysis. "
            "Checks thresholds, censoring flags, and schema consistency. "
            "Returns a list of PASS/FAIL assertion results with evidence."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "risk_tier": {
                    "type": "string",
                    "enum": ["LOW", "MEDIUM", "HIGH"],
                    "description": "Predicted risk tier from the survival model.",
                },
                "survival_prob": {
                    "type": "number",
                    "description": "P(T > t_mission) from the survival model.",
                },
                "failure_mode": {
                    "type": "string",
                    "description": "Predicted or suspected failure mode label.",
                },
                "sensor_evidence": {
                    "type": "object",
                    "description": "Key sensor readings used to support the analysis.",
                },
            },
            "required": ["risk_tier", "survival_prob"],
        },
    },
]


# ---------------------------------------------------------------------------
# Sensor-based risk helper (used to correct degenerate survival model outputs)
# ---------------------------------------------------------------------------

def _sensor_risk(features: Dict[str, float]) -> Dict[str, Any]:
    """
    Rule-based risk assessment from raw sensor readings.

    The Cox model trained on synthetic data returns degenerate results
    (survival_prob ≈ 1.0, risk_score ≈ 0.0) for out-of-distribution inputs
    because the synthetic training feature ranges are narrow (thermal_0 ~25-55°C,
    electrical_1 ~0.1-0.4 A). This function provides a reliable override based
    directly on sensor values and also infers a failure mode label.

    Returns:
        {risk_score, survival_prob, risk_tier, failure_mode, sensor_contributions}
    """
    temp    = features.get("thermal_0",    25.0)
    delta_t = features.get("thermal_1",     0.0)
    voltage = features.get("electrical_0",  3.7)
    current = features.get("electrical_1",  0.5)
    cycle   = features.get("current_cycle", 0.0)

    # Normalised 0–1 risk contribution per channel
    # (0 = nominal, 1 = maximum risk)
    c_temp    = min(1.0, max(0.0, (temp    - 40.0)  / 80.0))   # onset 40 °C, max ~120 °C
    c_delta   = min(1.0, max(0.0, (delta_t - 10.0)  / 60.0))   # onset 10 °C swing
    c_volt    = min(1.0, max(0.0, (4.2     - voltage) / 1.5))   # risk as voltage drops
    c_current = min(1.0, max(0.0, (current  - 1.0)  / 3.0))    # onset 1.0 A
    c_cycle   = min(1.0, max(0.0, (cycle    - 50.0)  / 150.0))  # onset 50 cycles

    sensor_contributions = {
        "thermal_0":     round(c_temp,    4),
        "thermal_1":     round(c_delta,   4),
        "electrical_0":  round(c_volt,    4),
        "electrical_1":  round(c_current, 4),
        "current_cycle": round(c_cycle,   4),
    }

    # Weighted average — thermal sensors carry more weight for semiconductor devices
    weights = {"thermal_0": 0.30, "thermal_1": 0.20,
               "electrical_0": 0.20, "electrical_1": 0.20, "current_cycle": 0.10}
    risk_score = sum(weights[k] * v for k, v in sensor_contributions.items())
    risk_score    = round(min(1.0, risk_score), 4)
    survival_prob = round(1.0 - risk_score, 4)

    if risk_score >= 0.7:
        risk_tier = "HIGH"
    elif risk_score >= 0.3:
        risk_tier = "MEDIUM"
    else:
        risk_tier = "LOW"

    # Failure mode — ranked by most severe indicator
    if temp > 80 or delta_t > 50:
        failure_mode = "thermal_runaway"
    elif delta_t > 20 or cycle > 150:
        failure_mode = "solder_fatigue"
    elif voltage < 3.4 and cycle > 80:
        failure_mode = "electrochemical_degradation"
    elif current > 2.0:
        failure_mode = "electromigration"
    else:
        failure_mode = None

    return {
        "risk_score":           risk_score,
        "survival_prob":        survival_prob,
        "risk_tier":            risk_tier,
        "failure_mode":         failure_mode,
        "sensor_contributions": sensor_contributions,
    }


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def compute_rul_risk(
    unit_id: str,
    features: Dict[str, float],
    mission_time: int = 50,
) -> str:
    """Execute survival model prediction and return JSON result."""
    try:
        from models.survival import load_model, predict_rul

        model = load_model("cox_default")
        feature_cols = load_model("feature_cols_default")
        result = predict_rul(
            model=model,
            features=features,
            feature_cols=feature_cols,
            mission_time=mission_time,
            model_type="cox",
        )
        result["unit_id"] = unit_id
    except FileNotFoundError:
        # Model not trained yet — train on synthetic data
        from models.survival import train_default_model, predict_rul
        model, feature_cols = train_default_model()
        result = predict_rul(
            model=model,
            features=features,
            feature_cols=feature_cols,
            mission_time=mission_time,
            model_type="cox",
        )
        result["unit_id"] = unit_id
        result["note"] = "Used synthetic training data. Run with real dataset for production."
    except Exception as e:
        import traceback
        traceback.print_exc()
        return json.dumps({"error": str(e), "unit_id": unit_id})

    # ── Sensor-based correction ──────────────────────────────────────────────
    # The Cox model trained on synthetic data extrapolates poorly for extreme
    # sensor values. Detect degenerate output (survival_prob ≥ 0.99 despite
    # significant sensor risk) and replace with sensor-based values.
    sensor = _sensor_risk(features)

    cox_is_degenerate = (
        result.get("survival_prob", 1.0) >= 0.99
        and sensor["risk_score"] >= 0.3
    ) or result.get("risk_score", 0.0) == 0.0

    if cox_is_degenerate:
        result["risk_score"]    = sensor["risk_score"]
        result["survival_prob"] = sensor["survival_prob"]
        result["risk_tier"]     = sensor["risk_tier"]
        note = "Sensor-based override applied (Cox model extrapolation outside training range)."
        result["note"] = (result.get("note", "") + " " + note).strip()

    # Always use sensor-inferred failure_mode when the model returns none
    if not result.get("failure_mode") and sensor.get("failure_mode"):
        result["failure_mode"] = sensor["failure_mode"]

    # Attach per-channel contributions so format_output can apply the
    # sensor-sum fallback independently of Reflexion output
    result["sensor_contributions"] = sensor["sensor_contributions"]

    return json.dumps(result)


def retrieve_fa_cases(query: str, k: int = 5) -> str:
    """Query RAG library and return formatted FA cases."""
    try:
        from rag.pipeline import get_rag_pipeline
        rag = get_rag_pipeline()
        docs = rag.retrieve(query, k=k)
        context = rag.format_context(docs)
        return json.dumps({
            "query": query,
            "num_results": len(docs),
            "context": context,
            "sources": [
                {
                    "failure_mode": d["metadata"].get("failure_mode"),
                    "standard": d["metadata"].get("standard"),
                    "distance": d["distance"],
                }
                for d in docs
            ],
        })
    except Exception as e:
        return json.dumps({"error": str(e), "query": query})


def validate_assertions(
    risk_tier: str,
    survival_prob: float,
    failure_mode: str = None,
    sensor_evidence: Dict[str, Any] = None,
) -> str:
    """
    Apply hard rule-gated assertions.
    Returns a list of assertion results.
    """
    assertions = []
    sensor_evidence = sensor_evidence or {}

    # Rule 1: HIGH risk must have survival_prob < 0.3
    if risk_tier == "HIGH":
        passed = survival_prob < 0.3
        assertions.append({
            "rule": "HIGH_RISK_THRESHOLD",
            "status": "PASS" if passed else "FAIL",
            "detail": f"P(T>t_mission)={survival_prob:.4f}, expected <0.3 for HIGH tier.",
        })

    # Rule 2: LOW risk must have survival_prob > 0.7
    if risk_tier == "LOW":
        passed = survival_prob > 0.7
        assertions.append({
            "rule": "LOW_RISK_THRESHOLD",
            "status": "PASS" if passed else "FAIL",
            "detail": f"P(T>t_mission)={survival_prob:.4f}, expected >0.7 for LOW tier.",
        })

    # Rule 3: survival_prob must be in [0, 1]
    assertions.append({
        "rule": "VALID_PROBABILITY",
        "status": "PASS" if 0.0 <= survival_prob <= 1.0 else "FAIL",
        "detail": f"survival_prob={survival_prob}",
    })

    # Rule 4: failure_mode must be provided for HIGH risk
    if risk_tier == "HIGH" and not failure_mode:
        assertions.append({
            "rule": "FAILURE_MODE_REQUIRED_FOR_HIGH",
            "status": "FAIL",
            "detail": "Failure mode label required when risk_tier=HIGH.",
        })
    elif risk_tier == "HIGH" and failure_mode:
        assertions.append({
            "rule": "FAILURE_MODE_REQUIRED_FOR_HIGH",
            "status": "PASS",
            "detail": f"Failure mode '{failure_mode}' provided.",
        })

    # Rule 5: Thermal runaway escalation
    temp = sensor_evidence.get("thermal_0", None)
    if temp is not None and float(temp) > 80:
        assertions.append({
            "rule": "THERMAL_RUNAWAY_THRESHOLD",
            "status": "FAIL" if float(temp) > 80 else "PASS",
            "detail": f"Temperature={temp}°C exceeds 80°C thermal runaway risk threshold.",
        })

    all_passed = all(a["status"] == "PASS" for a in assertions)
    return json.dumps({
        "all_passed": all_passed,
        "assertions": assertions,
        "triage_action": _triage_action(risk_tier, all_passed),
    })


def _triage_action(risk_tier: str, assertions_passed: bool) -> str:
    # Severity is driven by risk_tier first; assertion failures add a note
    # but never escalate a LOW-risk device to ESCALATE.
    if risk_tier == "HIGH":
        return "ESCALATE: Contact reliability engineering within 24h."
    elif risk_tier == "MEDIUM":
        if not assertions_passed:
            return "MONITOR: Schedule re-test within 2 weeks (assertion failures detected — review sensor data)."
        return "MONITOR: Schedule re-test within 2 weeks."
    else:  # LOW
        if not assertions_passed:
            return "MONITOR: LOW risk but assertion failures detected — verify sensor readings."
        return "CONTINUE: Normal monitoring cycle."


# ---------------------------------------------------------------------------
# Tool dispatcher
# ---------------------------------------------------------------------------

def dispatch_tool(tool_name: str, tool_input: Dict[str, Any]) -> str:
    """Execute a tool by name and return its string result."""
    if tool_name == "compute_rul_risk":
        return compute_rul_risk(**tool_input)
    elif tool_name == "retrieve_fa_cases":
        return retrieve_fa_cases(**tool_input)
    elif tool_name == "validate_assertions":
        return validate_assertions(**tool_input)
    else:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})


# ---------------------------------------------------------------------------
# Ollama tool format (OpenAI-compatible function-calling schema)
# ---------------------------------------------------------------------------

def to_ollama_tools() -> list:
    """Convert TOOL_DEFINITIONS (Anthropic format) to Ollama/OpenAI format."""
    ollama_tools = []
    for t in TOOL_DEFINITIONS:
        ollama_tools.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        })
    return ollama_tools

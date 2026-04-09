"""
LangGraph StateGraph -- Reliability AI Agent (Ollama / Llama backend)

Pipeline stages:
  START
    -> analyze_input       (parse and validate device data)
    -> call_llm_with_tools (Llama tool-use loop via Ollama)
    -> reflexion_check     (Reflexion self-critique, max 2 rounds)
    -> format_output       (structure triage-ready JSON)
  END
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, Optional, TypedDict

import ollama
from langgraph.graph import StateGraph, END

from agent.tools import to_ollama_tools, dispatch_tool
from agent.reflexion import reflexion_check

MODEL = "llama3.1"   # change to "qwen2.5:72b" or "mistral" if preferred


# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    unit_id: str
    input_features: Dict[str, float]
    lot_id: Optional[str]
    messages: List[Dict[str, Any]]
    rul_result: Optional[Dict[str, Any]]
    fa_cases: Optional[str]
    assertion_result: Optional[Dict[str, Any]]
    draft_report: Optional[str]
    final_report: Optional[str]
    reflexion_fields: Optional[Dict[str, Any]]   # reconciled post-Reflexion structured fields
    critique_log: List[str]
    error: Optional[str]


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert reliability engineering AI agent specializing in "
    "multi-modal failure analysis and Remaining Useful Life (RUL) prediction.\n\n"
    "Your workflow:\n"
    "1. Call compute_rul_risk with the provided sensor features.\n"
    "2. Call retrieve_fa_cases with a technical query based on the risk level.\n"
    "3. Call validate_assertions with the risk tier and survival probability.\n"
    "4. Write a concise triage-ready report with:\n"
    "   - RUL estimate and risk tier (backed by survival probability)\n"
    "   - Predicted failure mode (backed by FA cases)\n"
    "   - Assertion results (PASS/FAIL)\n"
    "   - Recommended triage action\n\n"
    "Be specific. Every claim must be backed by tool outputs. "
    "Do not speculate beyond what the tools return."
)


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def analyze_input(state: AgentState) -> AgentState:
    """Validate input and build initial message."""
    unit_id = state.get("unit_id", "unknown")
    features = state.get("input_features", {})

    initial_message = {
        "role": "user",
        "content": (
            f"Analyze device: unit_id='{unit_id}'\n"
            f"Sensor features: {json.dumps(features, indent=2)}\n\n"
            "Please perform a complete RUL analysis using all available tools, "
            "then produce a triage-ready reliability report."
        ),
    }
    return {**state, "messages": [initial_message], "critique_log": []}


def call_llm_with_tools(state: AgentState) -> AgentState:
    """
    Run the Ollama agentic tool-use loop.
    Continues until the model stops calling tools.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + list(state["messages"])
    tools = to_ollama_tools()

    rul_result = None
    fa_cases = None
    assertion_result = None

    # Agentic loop -- cap at 10 iterations
    for _ in range(10):
        response = ollama.chat(
            model=MODEL,
            messages=messages,
            tools=tools,
        )

        msg = response.message
        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": msg.tool_calls or []})

        # No tool calls -- model is done
        if not msg.tool_calls:
            break

        # Execute each tool call
        for tc in msg.tool_calls:
            fn = tc.function
            tool_name = fn.name
            try:
                tool_input = json.loads(fn.arguments) if isinstance(fn.arguments, str) else fn.arguments
            except (json.JSONDecodeError, TypeError):
                tool_input = {}

            tool_output = dispatch_tool(tool_name, tool_input)

            # Cache key results
            if tool_name == "compute_rul_risk":
                try:
                    rul_result = json.loads(tool_output)
                except json.JSONDecodeError:
                    pass
            elif tool_name == "retrieve_fa_cases":
                try:
                    fa_result = json.loads(tool_output)
                    fa_cases = fa_result.get("context", tool_output)
                except json.JSONDecodeError:
                    fa_cases = tool_output
            elif tool_name == "validate_assertions":
                try:
                    assertion_result = json.loads(tool_output)
                except json.JSONDecodeError:
                    pass

            messages.append({
                "role": "tool",
                "content": tool_output,
            })

    # Fallback: directly invoke tools if the LLM didn't call them
    if rul_result is None:
        from agent.tools import compute_rul_risk as _compute_rul_risk
        raw = _compute_rul_risk(
            unit_id=state["unit_id"],
            features=state["input_features"],
        )
        try:
            rul_result = json.loads(raw)
        except json.JSONDecodeError:
            pass

    if fa_cases is None:
        from agent.tools import retrieve_fa_cases as _retrieve_fa_cases
        risk = (rul_result or {}).get("risk_tier", "MEDIUM")
        raw = _retrieve_fa_cases(query=f"{risk} risk device failure thermal electrical degradation")
        try:
            fa_result = json.loads(raw)
            fa_cases = fa_result.get("context", raw)
        except json.JSONDecodeError:
            fa_cases = raw

    if assertion_result is None and rul_result:
        from agent.tools import validate_assertions as _validate_assertions
        raw = _validate_assertions(
            risk_tier=rul_result.get("risk_tier", "MEDIUM"),
            survival_prob=rul_result.get("survival_prob", 0.5),
            sensor_evidence=state["input_features"],
        )
        try:
            assertion_result = json.loads(raw)
        except json.JSONDecodeError:
            pass

    # Extract final text from last assistant message
    draft_report = ""
    for msg in reversed(messages):
        if msg.get("role") == "assistant" and msg.get("content"):
            draft_report = msg["content"]
            break

    return {
        **state,
        "messages": messages,
        "rul_result": rul_result,
        "fa_cases": fa_cases,
        "assertion_result": assertion_result,
        "draft_report": draft_report,
    }


def run_reflexion(state: AgentState) -> AgentState:
    """Run Reflexion self-check on the draft report (max 2 rounds)."""
    draft = state.get("draft_report", "")
    if not draft:
        return {**state, "final_report": "ERROR: No draft report generated.",
                "critique_log": [], "reflexion_fields": {}}

    final_report, critique_log, reflexion_fields = reflexion_check(
        draft,
        max_rounds=2,
        rul_result=state.get("rul_result"),
        assertion_result=state.get("assertion_result"),
    )
    return {**state, "final_report": final_report, "critique_log": critique_log,
            "reflexion_fields": reflexion_fields}


def format_output(state: AgentState) -> AgentState:
    """Package the triage output with metadata.

    Field priority (highest → lowest):
      1. reflexion_fields  — values extracted from the post-Reflexion narrative.
      2. rul_result        — survival model output (already sensor-corrected).
      3. assertion_result  — rule-gated assertion outputs.
      4. sensor-sum fallback — upgrades a degenerate LOW result to MEDIUM when
                               individual sensor contributions sum > 0.5.
    """
    rul        = state.get("rul_result") or {}
    assertions = state.get("assertion_result") or {}
    rf         = state.get("reflexion_fields") or {}

    def _pick(key, default=None):
        """Return first non-None value across rf → rul → default."""
        v = rf.get(key)
        if v is not None:
            return v
        v = rul.get(key)
        if v is not None:
            return v
        return default

    risk_tier     = _pick("risk_tier", "UNKNOWN")
    rul_estimate  = _pick("rul_estimate")
    survival_prob = _pick("survival_prob")
    risk_score    = _pick("risk_score")
    failure_mode  = _pick("failure_mode") or _infer_failure_mode(state)
    triage_action = rf.get("triage_action") or assertions.get("triage_action", "See report.")

    # ── Sensor-sum fallback ──────────────────────────────────────────────────
    # If the individual per-sensor contributions (attached by compute_rul_risk)
    # sum to > 0.5 but the resolved risk_tier is still LOW, the survival model
    # gave a degenerate answer that wasn't fully corrected. Upgrade to MEDIUM.
    sensor_contribs = rul.get("sensor_contributions", {})
    if sensor_contribs:
        contrib_sum = sum(sensor_contribs.values())
        if contrib_sum > 0.5 and risk_tier == "LOW":
            risk_tier = "MEDIUM"
            # Derive consistent numerical values from the contribution sum
            if risk_score is None or risk_score < 0.3:
                risk_score    = round(min(0.69, contrib_sum / len(sensor_contribs)), 4)
                survival_prob = round(1.0 - risk_score, 4)

    # ── Triage consistency check ─────────────────────────────────────────────
    # Ensure the triage_action severity matches the displayed risk_tier so the
    # UI never shows "LOW risk → ESCALATE" or "HIGH risk → CONTINUE".
    triage_action = _consistent_triage(risk_tier, triage_action, assertions.get("all_passed"))

    structured = {
        "unit_id":          state["unit_id"],
        "risk_tier":        risk_tier,
        "rul_estimate":     rul_estimate,
        "survival_prob":    survival_prob,
        "risk_score":       risk_score,
        "failure_mode":     failure_mode,
        "triage_action":    triage_action,
        "assertions_passed": assertions.get("all_passed", None),
        "report":           state.get("final_report", ""),
        "critique_log":     state.get("critique_log", []),
    }
    return {**state, "final_report": json.dumps(structured, indent=2)}


def _consistent_triage(risk_tier: str, triage_action: str, assertions_passed) -> str:
    """
    Enforce severity consistency between risk_tier and triage_action.
    LOW  → never ESCALATE
    HIGH → never CONTINUE
    """
    ta = (triage_action or "").upper()
    if risk_tier == "HIGH" and "ESCALATE" not in ta:
        return "ESCALATE: Contact reliability engineering within 24h."
    if risk_tier == "MEDIUM" and "ESCALATE" in ta:
        return "MONITOR: Schedule re-test within 2 weeks."
    if risk_tier == "LOW" and "ESCALATE" in ta:
        return (
            "CONTINUE: Normal monitoring cycle."
            if assertions_passed
            else "MONITOR: LOW risk but assertion failures detected — verify sensor readings."
        )
    return triage_action


def _infer_failure_mode(state: AgentState) -> str:
    fa = state.get("fa_cases", "") or ""
    if "solder_fatigue" in fa:
        return "solder_fatigue"
    if "bearing_spallation" in fa:
        return "bearing_spallation"
    if "oxidation" in fa:
        return "oxidation"
    if "thermal_runaway" in fa:
        return "thermal_runaway"

    # Heuristic from sensor features when FA lookup has no match
    features = state.get("input_features", {})
    temp = features.get("thermal_0", 0)
    cycle = features.get("current_cycle", 0)
    voltage = features.get("electrical_0", 4.0)
    if temp > 75:
        return "thermal_runaway"
    if voltage < 3.5 and cycle > 100:
        return "electrochemical_degradation"
    if cycle > 150:
        return "wear_fatigue"
    return "early_degradation"


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

def build_agent() -> Any:
    builder = StateGraph(AgentState)
    builder.add_node("analyze_input", analyze_input)
    builder.add_node("call_llm_with_tools", call_llm_with_tools)
    builder.add_node("run_reflexion", run_reflexion)
    builder.add_node("format_output", format_output)
    builder.set_entry_point("analyze_input")
    builder.add_edge("analyze_input", "call_llm_with_tools")
    builder.add_edge("call_llm_with_tools", "run_reflexion")
    builder.add_edge("run_reflexion", "format_output")
    builder.add_edge("format_output", END)
    return builder.compile()


def run_agent(
    unit_id: str,
    features: Dict[str, float],
    lot_id: str = "UNKNOWN",
) -> Dict[str, Any]:
    agent = build_agent()
    initial_state: AgentState = {
        "unit_id": unit_id,
        "input_features": features,
        "lot_id": lot_id,
        "messages": [],
        "rul_result": None,
        "fa_cases": None,
        "assertion_result": None,
        "draft_report": None,
        "final_report": None,
        "reflexion_fields": None,
        "critique_log": [],
        "error": None,
    }
    result = agent.invoke(initial_state)
    try:
        return json.loads(result["final_report"])
    except (json.JSONDecodeError, TypeError):
        return {"report": result.get("final_report", ""), "error": "Parse error"}

"""
Reflexion-style self-check loop using Ollama / Llama.

- Critiques the agent output against 3 reliability criteria
- PASS: accepted as-is
- REVISE:<feedback>: agent revises and re-checks
- Capped at max_rounds (default 2) per spec
"""

from __future__ import annotations

import json
import re

import ollama

MODEL = "llama3.1"

CRITIQUE_PROMPT = """\
You are a reliability engineering expert reviewing an AI-generated RUL prediction report.

Verified tool outputs (ground truth — do not contradict these values):
{tool_outputs}

Review this prediction output:
{agent_output}

Evaluate strictly against these criteria:
1. Are risk scores backed by specific sensor evidence (linked to actual values)?
2. Are failure mode labels consistent with the retrieved FA cases?
3. Are any assertions made without supporting data?
4. Does the narrative correctly reflect the verified tool output values above?

Respond with EXACTLY one of:
- "PASS" (if all criteria are met)
- "REVISE: <specific, actionable feedback>" (if any criterion fails)

Be concise. Do not add extra commentary."""

REVISE_PROMPT = """\
You are a reliability engineering AI agent. Your previous output had issues.

Verified tool outputs (ground truth — use these exact values in your revision):
{tool_outputs}

Original output:
{agent_output}

Critique received:
{critique}

Revise the output to address the critique. The revised report MUST use the exact
numerical values from the verified tool outputs above. Do not invent new numbers.
Return the revised triage report only."""

EXTRACT_PROMPT = """\
Extract structured fields from this reliability triage report.
Return ONLY a valid JSON object with these exact keys (use null if a field is not stated):

{{
  "risk_tier": "LOW" or "MEDIUM" or "HIGH" or null,
  "rul_estimate": <number or null>,
  "survival_prob": <number between 0 and 1, or null>,
  "failure_mode": "<string or null>",
  "triage_action": "<string or null>"
}}

Report:
{report}"""


def _format_tool_outputs(rul_result: dict | None, assertion_result: dict | None) -> str:
    """Produce a compact ground-truth summary for injection into prompts."""
    parts = []
    if rul_result:
        parts.append(
            f"survival_model: risk_tier={rul_result.get('risk_tier')}, "
            f"rul_estimate={rul_result.get('rul_estimate')}, "
            f"survival_prob={rul_result.get('survival_prob')}, "
            f"risk_score={rul_result.get('risk_score')}, "
            f"failure_mode={rul_result.get('failure_mode')}"
        )
    if assertion_result:
        parts.append(
            f"assertions: all_passed={assertion_result.get('all_passed')}, "
            f"triage_action={assertion_result.get('triage_action')}"
        )
    return "\n".join(parts) if parts else "No tool outputs available."


def extract_structured(final_output: str) -> dict:
    """
    Extract structured fields from the post-Reflexion narrative via LLM.
    Returns a dict with any subset of: risk_tier, rul_estimate, survival_prob,
    failure_mode, triage_action. Missing or unparseable fields are omitted.
    """
    try:
        response = ollama.chat(
            model=MODEL,
            messages=[{
                "role": "user",
                "content": EXTRACT_PROMPT.format(report=final_output),
            }],
        )
        text = (response.message.content or "").strip()
        match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
        if match:
            parsed = json.loads(match.group())
            # Keep only non-null values
            return {k: v for k, v in parsed.items() if v is not None}
    except Exception:
        pass
    return {}


def reflexion_check(
    agent_output: str,
    max_rounds: int = 2,
    rul_result: dict | None = None,
    assertion_result: dict | None = None,
) -> tuple[str, list[str], dict]:
    """
    Run Reflexion self-check loop on the agent's output.

    Args:
        agent_output:     Draft narrative report from the LLM tool-use loop.
        max_rounds:       Maximum critique/revise iterations (default 2).
        rul_result:       Structured output from compute_rul_risk tool (ground truth).
        assertion_result: Structured output from validate_assertions tool.

    Returns:
        (final_output, critique_log, extracted_fields)
        extracted_fields — structured values parsed from the final narrative,
        reconciled against the ground-truth tool outputs.
    """
    tool_outputs_str = _format_tool_outputs(rul_result, assertion_result)
    critique_log = []
    current_output = agent_output

    for round_num in range(1, max_rounds + 1):
        # Step 1: Critique
        critique_response = ollama.chat(
            model=MODEL,
            messages=[{
                "role": "user",
                "content": CRITIQUE_PROMPT.format(
                    tool_outputs=tool_outputs_str,
                    agent_output=current_output,
                ),
            }],
        )
        critique_text = (critique_response.message.content or "").strip()
        critique_log.append(f"Round {round_num} critique: {critique_text}")

        if critique_text.startswith("PASS"):
            critique_log.append(f"Round {round_num}: PASSED -- no revision needed.")
            break

        if not critique_text.startswith("REVISE:"):
            critique_log.append(f"Round {round_num}: Unexpected critique format, accepting output.")
            break

        feedback = critique_text[len("REVISE:"):].strip()

        # Step 2: Revise
        revise_response = ollama.chat(
            model=MODEL,
            messages=[{
                "role": "user",
                "content": REVISE_PROMPT.format(
                    tool_outputs=tool_outputs_str,
                    agent_output=current_output,
                    critique=feedback,
                ),
            }],
        )
        current_output = (revise_response.message.content or current_output).strip()
        critique_log.append(f"Round {round_num}: Output revised.")

        if round_num == max_rounds:
            critique_log.append("Max rounds reached -- accepting current output.")

    # Extract structured fields from the final post-Reflexion narrative.
    # Post-Reflexion values take priority — rul_result is used only as a
    # fallback for fields that the extraction could not parse.
    # (Previously numerical values were force-pinned to rul_result here,
    # which caused the summary card to always show the pre-Reflexion Cox
    # model values even when Reflexion had corrected the risk assessment.)
    extracted = extract_structured(current_output)

    if rul_result:
        # Fill in any fields the LLM extraction missed, but do NOT override
        # values that extraction successfully produced.
        for key in ("rul_estimate", "survival_prob", "risk_score",
                    "risk_tier", "failure_mode"):
            if extracted.get(key) is None and rul_result.get(key) is not None:
                extracted[key] = rul_result[key]
        # Sanitise risk_tier — reject noise strings that aren't valid labels
        if extracted.get("risk_tier") not in ("LOW", "MEDIUM", "HIGH"):
            extracted["risk_tier"] = rul_result.get("risk_tier")

    if assertion_result and not extracted.get("triage_action"):
        extracted["triage_action"] = assertion_result.get("triage_action")

    return current_output, critique_log, extracted

"""
AIR Agent — Entry point

Usage:
  # 1. Download datasets
  python download_data.py

  # 2. Run a quick analysis (CLI)
  python main.py --unit-id DUT_001 --thermal 45.2 12.5 --electrical 3.65 1.2 --cycle 120

  # 3. Start the FastAPI server
  python main.py --serve

  # 4. Run the demo (no data download needed)
  python main.py --demo
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def main():
    parser = argparse.ArgumentParser(description="AIR Agent — Reliability AI")
    parser.add_argument("--unit-id", default="DUT_001", help="Device unit ID")
    parser.add_argument("--lot-id", default="UNKNOWN", help="Lot ID")
    parser.add_argument("--thermal", nargs="+", type=float, default=[45.0, 12.0],
                        help="Thermal features (temp °C, delta_T, ...)")
    parser.add_argument("--electrical", nargs="+", type=float, default=[3.65, 1.2],
                        help="Electrical features (voltage, current, ...)")
    parser.add_argument("--cycle", type=int, default=120, help="Current cycle count")
    parser.add_argument("--mission-time", type=int, default=50, help="Mission horizon (cycles)")
    parser.add_argument("--serve", action="store_true", help="Start FastAPI server")
    parser.add_argument("--demo", action="store_true", help="Run a demo analysis")
    args = parser.parse_args()

    # Verify Ollama is running and llama3.1 is available
    try:
        import ollama
        ollama.chat(model="llama3.1", messages=[{"role": "user", "content": "ping"}])
    except Exception as e:
        print(f"ERROR: Cannot reach Ollama — {e}")
        print("  Make sure Ollama is running:  ollama serve")
        print("  And the model is pulled:      ollama pull llama3.1")
        sys.exit(1)

    if args.serve:
        import uvicorn
        print("Starting FastAPI server at http://localhost:8000")
        print("  API docs: http://localhost:8000/docs")
        uvicorn.run("api.server:app", host="0.0.0.0", port=8000, reload=False)
        return

    if args.demo:
        _run_demo()
        return

    # Run single-unit analysis
    features = {"current_cycle": float(args.cycle)}
    for i, v in enumerate(args.thermal):
        features[f"thermal_{i}"] = v
    for i, v in enumerate(args.electrical):
        features[f"electrical_{i}"] = v

    print(f"\nRunning reliability analysis for unit: {args.unit_id}")
    print(f"Features: {json.dumps(features, indent=2)}\n")

    from agent.graph import run_agent
    result = run_agent(
        unit_id=args.unit_id,
        features=features,
        lot_id=args.lot_id,
    )

    print("\n" + "=" * 60)
    print("TRIAGE REPORT")
    print("=" * 60)
    print(f"Unit ID:      {result.get('unit_id')}")
    print(f"Risk Tier:    {result.get('risk_tier')}")
    print(f"RUL Estimate: {result.get('rul_estimate')} cycles")
    print(f"Survival P:   {result.get('survival_prob')}")
    print(f"Failure Mode: {result.get('failure_mode')}")
    print(f"Action:       {result.get('triage_action')}")
    print(f"\nReport:\n{result.get('report', '')}")
    if result.get("critique_log"):
        print(f"\nReflexion log:\n" + "\n".join(result["critique_log"]))


def _run_demo():
    """Run a quick demo with three synthetic devices at different degradation levels."""
    from agent.graph import run_agent

    scenarios = [
        {
            "unit_id": "DEMO_LOW_001",
            "features": {"thermal_0": 35.0, "thermal_1": 5.0, "electrical_0": 3.72, "electrical_1": 0.8, "current_cycle": 20},
            "lot_id": "DEMO_LOT",
            "description": "Early-life device, minimal degradation",
        },
        {
            "unit_id": "DEMO_MED_002",
            "features": {"thermal_0": 55.0, "thermal_1": 18.0, "electrical_0": 3.60, "electrical_1": 1.4, "current_cycle": 90},
            "lot_id": "DEMO_LOT",
            "description": "Mid-life device, moderate wear",
        },
        {
            "unit_id": "DEMO_HIGH_003",
            "features": {"thermal_0": 82.0, "thermal_1": 35.0, "electrical_0": 3.40, "electrical_1": 2.1, "current_cycle": 175},
            "lot_id": "DEMO_LOT",
            "description": "Late-life device, high degradation",
        },
    ]

    for scenario in scenarios:
        print(f"\n{'=' * 60}")
        print(f"Demo: {scenario['description']}")
        print(f"Unit: {scenario['unit_id']}")
        print("=" * 60)

        result = run_agent(
            unit_id=scenario["unit_id"],
            features=scenario["features"],
            lot_id=scenario["lot_id"],
        )

        print(f"  Risk Tier:    {result.get('risk_tier', 'N/A')}")
        print(f"  RUL Estimate: {result.get('rul_estimate')} cycles")
        print(f"  Failure Mode: {result.get('failure_mode', 'N/A')}")
        print(f"  Action:       {result.get('triage_action', 'N/A')}")


if __name__ == "__main__":
    main()

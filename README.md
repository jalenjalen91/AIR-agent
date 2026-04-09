# AIR Agent — AI Reliability Agent

Predicts device failure and Remaining Useful Life (RUL) from sensor readings using a multi-modal AI pipeline: survival models (Cox PH), RAG-backed failure analysis, and a self-correcting LLM agent (Reflexion loop via Ollama).

**Outputs per device:**
- RUL estimate (cycles remaining)
- Risk tier: `LOW` / `MEDIUM` / `HIGH`
- Survival probability P(T > mission horizon)
- Predicted failure mode (backed by FA/SOP library)
- Triage action: `CONTINUE` / `MONITOR` / `ESCALATE`

---

## Prerequisites

**1. Install Ollama and pull the model**
```bash
# Install from https://ollama.com
ollama serve                # start the local LLM server (keep this running)
ollama pull llama3.1        # download the 8B model (~4.7 GB, one-time)
```

**2. Set up Python environment**
```bash
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Running the Agent

### Demo — three synthetic devices (no data download needed)
```bash
python main.py --demo
```
Runs low / medium / high degradation scenarios and prints triage results.

### Streamlit UI — interactive web interface
```bash
streamlit run ui.py
# Opens at http://localhost:8501
```
Provides sensor input sliders, preset demo buttons, and a results dashboard with risk metrics, full report, and Reflexion critique log.

### CLI — analyze a single device
```bash
python main.py \
  --unit-id DUT_001 \
  --lot-id LOT_A \
  --thermal 45.2 12.5 \
  --electrical 3.65 1.2 \
  --cycle 120 \
  --mission-time 50
```

| Flag | Description | Default |
|---|---|---|
| `--unit-id` | Device identifier | `DUT_001` |
| `--lot-id` | Manufacturing lot | `UNKNOWN` |
| `--thermal` | Thermal readings: `temp_°C  delta_T  ...` | `45.0 12.0` |
| `--electrical` | Electrical readings: `voltage  current  ...` | `3.65 1.2` |
| `--cycle` | Current cycle count (device age) | `120` |
| `--mission-time` | Mission horizon in cycles | `50` |

### REST API server
```bash
python main.py --serve
# API running at http://localhost:8000
# Interactive docs at http://localhost:8000/docs
```

**Example request:**
```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "unit_id": "DUT_001",
    "lot_id": "LOT_A",
    "thermal_features": [45.2, 12.5],
    "electrical_features": [3.65, 1.2],
    "current_cycle": 120,
    "mission_time": 50
  }'
```

---

## Project Structure

```
AIR_agent/
├── main.py              # Entry point (CLI + server launcher)
├── requirements.txt     # Python dependencies
├── agent/
│   ├── graph.py         # LangGraph StateGraph pipeline
│   ├── tools.py         # compute_rul_risk, retrieve_fa_cases, validate_assertions
│   └── reflexion.py     # Reflexion self-critique + revision loop
├── api/
│   └── server.py        # FastAPI REST server
├── rag/
│   └── pipeline.py      # ChromaDB + sentence-transformers RAG pipeline
├── models/
│   └── survival.py      # Cox PH survival model (train + predict)
├── schema/              # Pydantic data schemas
└── data/                # Downloaded datasets (git-ignored)
```

---

## Agent Pipeline

```
Sensor input
    │
    ▼
analyze_input         — validate and format device data
    │
    ▼
call_llm_with_tools   — Ollama/llama3.1 agentic loop
    │  ├─ compute_rul_risk       → Cox PH survival model
    │  ├─ retrieve_fa_cases      → RAG query (ChromaDB)
    │  └─ validate_assertions    → rule-gated hard checks
    │
    ▼
run_reflexion         — self-critique + revision (max 2 rounds)
    │
    ▼
format_output         — structured triage JSON
```

### RAG Knowledge Base

The agent retrieves from a ChromaDB vector store seeded with 10 failure mode documents covering JESD22, IPC-9701, MIL-HDBK-217, and IEC-62133 standards (solder fatigue, bearing spallation, electromigration, thermal runaway, and more). Embeddings use `all-MiniLM-L6-v2` locally — no external API calls.

### Reflexion Loop

After the LLM produces a draft report, a critique LLM evaluates it against three criteria (sensor-backed claims, FA consistency, unsupported assertions). If the critique returns `REVISE`, the agent revises the report with the critique feedback and the original tool outputs as ground truth. Capped at 2 rounds. The final structured output fields are reconciled against the ground-truth survival model values so the summary card always matches the report narrative.

"""
RAG pipeline — ChromaDB + sentence-transformers local embeddings.

Pre-populates the FA/SOP library with known failure mode descriptions
based on JESD22 / IPC-9701 / JEDEC patterns as specified in the MD.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any

CHROMA_DIR = str(Path(__file__).parent.parent / "fa_library")

# ---------------------------------------------------------------------------
# Seed knowledge base — failure mode library
# ---------------------------------------------------------------------------

FAILURE_MODE_DOCS = [
    {
        "id": "fm_solder_fatigue",
        "text": (
            "Solder joint fatigue: Cyclic thermal stress causes crack initiation at "
            "solder joint interfaces. Characteristic signatures include increasing "
            "resistance, intermittent opens, and correlation with thermal cycle count. "
            "JESD22-A104 thermal cycling test. IPC-9701 fatigue life prediction. "
            "Failure mode: solder_fatigue. Risk accelerates above 1000 thermal cycles."
        ),
        "metadata": {"failure_mode": "solder_fatigue", "standard": "JESD22-A104"},
    },
    {
        "id": "fm_oxidation",
        "text": (
            "Contact oxidation / corrosion: High temperature and humidity exposure "
            "causes oxide layer growth on metal contacts. Signatures: rising contact "
            "resistance, voltage drift under load, FTIR shows metal-oxide peaks. "
            "JESD22-A101 moisture resistance test. Failure mode: oxidation."
        ),
        "metadata": {"failure_mode": "oxidation", "standard": "JESD22-A101"},
    },
    {
        "id": "fm_intermetallic",
        "text": (
            "Intermetallic compound (IMC) growth: Solid-state diffusion at elevated "
            "temperature causes brittle Cu3Sn / Cu6Sn5 IMC layer thickening. "
            "SEM/EDS confirms Cu-Sn ratio shift. Mechanical strength degrades. "
            "Accelerated by isothermal aging above 100°C. IPC-7095 design guideline. "
            "Failure mode: intermetallic_growth."
        ),
        "metadata": {"failure_mode": "intermetallic_growth", "standard": "IPC-7095"},
    },
    {
        "id": "fm_delamination",
        "text": (
            "Package delamination: Moisture absorption followed by rapid vaporization "
            "during reflow (popcorning) or thermal shock separates mold compound from "
            "die paddle. C-SAM imaging shows delamination area. JESD22-A113 preconditioning. "
            "Risk correlates with moisture level (MSL rating) and ramp rate. "
            "Failure mode: delamination."
        ),
        "metadata": {"failure_mode": "delamination", "standard": "JESD22-A113"},
    },
    {
        "id": "fm_voiding",
        "text": (
            "Solder voiding: Flux outgassing during reflow traps voids in solder joints. "
            "X-ray inspection reveals void percentage. Voids > 25% area reduce thermal "
            "conductivity and fatigue life. IPC-7095C void acceptance criteria. "
            "High voiding correlates with early thermal fatigue failure. "
            "Failure mode: voiding."
        ),
        "metadata": {"failure_mode": "voiding", "standard": "IPC-7095C"},
    },
    {
        "id": "fm_electromigration",
        "text": (
            "Electromigration: High current density causes metal atom migration in "
            "interconnects, forming voids (opens) or hillocks (shorts). "
            "Signature: resistance increase proportional to sqrt(time) (Black's equation). "
            "Accelerated by temperature. JEDEC JEP119 electromigration guideline. "
            "Failure mode: electromigration."
        ),
        "metadata": {"failure_mode": "electromigration", "standard": "JEDEC-JEP119"},
    },
    {
        "id": "fm_capacitor_wear",
        "text": (
            "Capacitor degradation: Dielectric wear-out under voltage and temperature stress. "
            "ESR (equivalent series resistance) increases; capacitance decreases. "
            "EIS (electrochemical impedance spectroscopy) shows time constant shift. "
            "NASA capacitor electrical stress dataset characteristic. "
            "Failure mode: capacitor_wear. Risk tier HIGH when ESR > 2× nominal."
        ),
        "metadata": {"failure_mode": "capacitor_wear", "standard": "MIL-HDBK-217"},
    },
    {
        "id": "fm_bearing_spall",
        "text": (
            "Rolling element bearing spallation: Surface fatigue initiates pitting and "
            "spalling on raceways under cyclic Hertzian contact stress. "
            "Vibration RMS increases 3-5× at failure onset. Kurtosis > 4 indicates "
            "impulsive fault. NASA IMS bearing dataset run-to-failure characteristic. "
            "Failure mode: bearing_spallation. ASTM E2945 bearing diagnostics."
        ),
        "metadata": {"failure_mode": "bearing_spallation", "standard": "ASTM-E2945"},
    },
    {
        "id": "fm_thermal_runaway",
        "text": (
            "Li-ion thermal runaway: Exothermic chain reactions triggered by overcharge, "
            "short circuit, or mechanical abuse. SEI decomposition → lithium plating → "
            "separator melt → cell venting/fire. dT/dt > 1°C/s is critical threshold. "
            "Sandia calorimetry dataset signatures: gas release, temperature spike. "
            "Failure mode: thermal_runaway. Requires immediate intervention (risk_tier=HIGH)."
        ),
        "metadata": {"failure_mode": "thermal_runaway", "standard": "IEC-62133"},
    },
    {
        "id": "sop_thermal_cycling",
        "text": (
            "SOP — Thermal Cycling Assessment: Per JESD22-A104, perform 500-1000 cycles "
            "-40°C to +125°C with 15-min dwell. Monitor resistance in-situ. "
            "Weibull analysis on time-to-first-failure. Report characteristic life (η), "
            "shape parameter (β). β > 3 indicates wear-out. β < 1 indicates infant mortality."
        ),
        "metadata": {"failure_mode": "sop", "standard": "JESD22-A104"},
    },
    {
        "id": "sop_rul_triage",
        "text": (
            "SOP — RUL Triage Protocol: Risk tier HIGH → escalate to reliability engineering "
            "within 24h. Risk tier MEDIUM → schedule re-test within 2 weeks. "
            "Risk tier LOW → continue normal monitoring. "
            "Survival probability P(T > t_mission) < 0.3 → mandatory rework review. "
            "Evidence trail must include: sensor readings, survival model c-index, "
            "retrieved FA cases, and assertion log."
        ),
        "metadata": {"failure_mode": "sop", "standard": "internal"},
    },
]


# ---------------------------------------------------------------------------
# Pipeline class
# ---------------------------------------------------------------------------

class RAGPipeline:
    """
    ChromaDB-backed RAG pipeline with local sentence-transformer embeddings.
    """

    def __init__(self, persist_dir: str = CHROMA_DIR):
        import chromadb
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

        self._ef = SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name="fa_library",
            embedding_function=self._ef,
        )
        self._ensure_seeded()

    def _ensure_seeded(self):
        """Seed the collection with built-in failure mode docs if empty."""
        if self._collection.count() == 0:
            self._collection.add(
                ids=[d["id"] for d in FAILURE_MODE_DOCS],
                documents=[d["text"] for d in FAILURE_MODE_DOCS],
                metadatas=[d["metadata"] for d in FAILURE_MODE_DOCS],
            )
            print(f"  RAG: seeded {len(FAILURE_MODE_DOCS)} FA/SOP documents.")

    def add_documents(self, docs: List[Dict[str, Any]]):
        """
        Add custom documents to the RAG library.

        Args:
            docs: list of {"id": str, "text": str, "metadata": dict}
        """
        self._collection.add(
            ids=[d["id"] for d in docs],
            documents=[d["text"] for d in docs],
            metadatas=[d.get("metadata", {}) for d in docs],
        )

    def retrieve(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve top-k relevant FA/SOP documents.

        Returns list of {"text": str, "metadata": dict, "distance": float}
        """
        results = self._collection.query(
            query_texts=[query],
            n_results=min(k, self._collection.count()),
        )
        docs = []
        for text, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            docs.append({"text": text, "metadata": meta, "distance": round(dist, 4)})
        return docs

    def format_context(self, docs: List[Dict[str, Any]]) -> str:
        """Format retrieved docs as a readable context block."""
        parts = []
        for i, d in enumerate(docs, 1):
            mode = d["metadata"].get("failure_mode", "unknown")
            std = d["metadata"].get("standard", "")
            parts.append(
                f"[{i}] Failure mode: {mode} | Standard: {std}\n{d['text']}"
            )
        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Singleton helper
# ---------------------------------------------------------------------------

_pipeline: RAGPipeline | None = None


def get_rag_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline

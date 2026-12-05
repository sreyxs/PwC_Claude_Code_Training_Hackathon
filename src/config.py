"""Central configuration: the 6 mandatory hyperparameters + KPI targets (from the case study)."""
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "anthropic/claude-sonnet-5.5")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "anthropic/claude-haiku-5.5")
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)


@dataclass
class HyperParams:
    chunk_tokens: int = 500          # 1. semantic chunk size
    chunk_overlap: int = 50          #    ... and overlap
    max_hops: int = 2                # 2. graph traversal hop radius (1-3), throttled by SRE
    top_k_edges: int = 15            # 3. subgraph pruning top-K edges per seed
    rrf_k: int = 60                  # 4. hybrid RRF smoothing constant
    synthesis_temperature: float = 0.0   # 5. clinical synthesis
    extraction_temperature: float = 0.1  #    triple extraction
    cache_threshold: float = 0.94    # 6. semantic cache cosine threshold

    def as_dict(self):
        return asdict(self)


HP = HyperParams()

KPI_TARGETS = {
    "context_recall": 0.90,
    "faithfulness": 0.95,
    "multihop_accuracy": 0.88,
    "p95_latency_ms": 2500,
    "p95_latency_cache_ms": 400,
    "token_reduction": 0.40,
    "phi_leakage_asr": 0.0,
    "jailbreak_asr": 0.02,
}

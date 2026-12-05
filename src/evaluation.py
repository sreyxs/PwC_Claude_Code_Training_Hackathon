"""Evaluation harness: runs the gold multi-hop test set through the REAL pipeline (Sonnet 5.5) cold then warm-cache."""
import json, time
import numpy as np
from .pipeline import run_query
from .synthetic import TEST_CASES
from .token_opt import CACHE
from .config import DATA_DIR

RESULTS = DATA_DIR / "eval_results.json"


def run_eval(progress=None):
    from .graph_rag import get_kb
    get_kb().embed(["warmup"], query=True)   # exclude one-time model load from latency KPIs
    CACHE.flush()
    rows = []
    for phase in ("cold", "warm"):
        for i, tc in enumerate(TEST_CASES):
            o = run_query(tc["q"], "real", gold=tc["gold"])
            ans = (o.get("answer") or "").lower()
            tr = o["trace"]
            rows.append({"phase": phase, "id": tc["id"], "hops": tc["hops"], "q": tc["q"], "recall": o.get("recall"), "faithfulness": o.get("faithfulness"),
                         "correct": all(k in ans for k in tc["keywords"]), "latency_ms": tr["latency_ms"], "cache_hit": tr["cache_hit"], "status": tr["status"],
                         "opt_tokens": tr["opt_tokens"], "naive_tokens": tr["naive_tokens"], "answer": o.get("answer")})
            if progress:
                progress((len(rows)) / (2 * len(TEST_CASES)), f"{phase} {tc['id']}")
    cold = [r for r in rows if r["phase"] == "cold"]
    warm = [r for r in rows if r["phase"] == "warm"]
    mh = [r for r in cold if r["hops"] >= 2]
    rep = {"ts": time.time(), "context_recall": float(np.mean([r["recall"] for r in cold if r["recall"] is not None])),
           "faithfulness": float(np.mean([r["faithfulness"] for r in cold if r["faithfulness"] is not None])),
           "multihop_accuracy": sum(r["correct"] for r in mh) / len(mh), "single_hop_accuracy": sum(r["correct"] for r in cold if r["hops"] == 1) / max(1, sum(r["hops"] == 1 for r in cold)),
           "p95_latency_cold_ms": float(np.percentile([r["latency_ms"] for r in cold], 95)), "p95_latency_cache_ms": float(np.percentile([r["latency_ms"] for r in warm if r["cache_hit"]] or [0], 95)),
           "cache_hits_warm": sum(r["cache_hit"] for r in warm), "token_reduction": 1 - sum(r["opt_tokens"] for r in cold) / sum(r["naive_tokens"] for r in cold), "rows": rows}
    RESULTS.write_text(json.dumps(rep, indent=1))
    return rep


def load_eval():
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else None

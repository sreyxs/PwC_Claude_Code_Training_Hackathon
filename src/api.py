"""FastAPI service (deployed as Azure Container App). `mode=sim` uses the synthetic LLM path so k6/JMeter can drive
1,000 VUs without burning LLM budget; `mode=real` calls Sonnet 5.5 via OpenRouter."""
import time
from fastapi import FastAPI
from pydantic import BaseModel
from .pipeline import run_query
from .platform_runtime import get_platform
from .telemetry import STORE
from .agents.observability import window_metrics
from .token_opt import CACHE
from .config import HP

api = FastAPI(title="Healthcare Graph RAG + Observability/SRE/RCA/RedTeam")


class Q(BaseModel):
    query: str
    mode: str = "sim"


@api.on_event("startup")
def _start():
    p = get_platform(); p.auto_faults = False; p.rate = 0   # API-driven traffic only; agents still tick
    p.start()


@api.get("/health")
def health():
    st = STORE.state
    return {"status": "ok", "breaker": st.breaker, "max_hops": st.max_hops, "model": st.model, "uptime_s": time.time() - STORE.t0}


@api.post("/query")
def query(q: Q):
    o = run_query(q.query, q.mode)
    tr = o["trace"]
    return {"answer": o["answer"], "status": tr["status"], "latency_ms": tr["latency_ms"], "cache_hit": tr["cache_hit"], "faithfulness": tr["faithfulness"],
            "tokens": {"optimized": tr["opt_tokens"], "naive": tr["naive_tokens"]}, "breaker": STORE.state.breaker}


@api.get("/metrics")
def metrics():
    m = window_metrics(STORE.recent_traces(200))
    return {**m, "cache_hit_ratio_global": CACHE.hit_ratio, "hyperparameters": HP.as_dict(), "incidents": len(STORE.incidents)}

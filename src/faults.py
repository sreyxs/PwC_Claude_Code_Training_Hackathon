"""Synthetic fault scenarios (ground truth known to the simulator, hidden from the agents)."""
import time, threading
from . import config

SCENARIOS = {
    "load_spike": {"label": "Traffic spike (1,000 VU burst)", "alert": "p95_latency", "effective": ["reduce_hops", "open_circuit_breaker"], "duration": 55},
    "llm_rate_limit": {"label": "LLM provider HTTP 429 storm", "alert": "llm_429", "effective": ["fallback_model"], "duration": 55},
    "cosmos_ru_throttle": {"label": "Cosmos DB RU/s throttling", "alert": "cosmos_ru_throttle", "effective": ["scale_ru", "open_circuit_breaker"], "duration": 70},
    "mcp_tool_timeout": {"label": "MCP tool timeouts (terminology/graph server)", "alert": "mcp_timeout", "effective": ["retry_backoff_mcp"], "duration": 70},
    "stale_cache": {"label": "Stale/poisoned semantic cache after graph re-index", "alert": "faithfulness_drop", "effective": ["flush_cache"], "duration": 70},
}
ACTIVE = {}     # name -> {"id","started","incident"}
_lock = threading.Lock()


def inject(name):
    with _lock:
        if name in ACTIVE:
            return None
        fid = f"F-{name}-{int(time.time())}"
        ACTIVE[name] = {"id": fid, "started": time.time()}
        return fid


def clear(name):
    with _lock:
        return ACTIVE.pop(name, None)


def is_active(name):
    return name in ACTIVE


def action_active(action, st):
    return {"reduce_hops": st.max_hops == 1, "fallback_model": st.model == config.FALLBACK_MODEL,
            "open_circuit_breaker": st.breaker == "open", "scale_ru": st.ru_scaled, "retry_backoff_mcp": st.mcp_retry,
            "flush_cache": st.cache_flushed_at > 0}.get(action, False)


def mitigated(name, st):
    """Fault effect is neutralised when any effective action is currently applied (set after fault start for cache flush)."""
    f = ACTIVE.get(name)
    if not f:
        return True
    for a in SCENARIOS[name]["effective"]:
        if a == "flush_cache":
            if st.cache_flushed_at > f["started"]:
                return True
        elif action_active(a, st):
            return True
    return False

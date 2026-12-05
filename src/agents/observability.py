"""Observability agent: rolling KPI telemetry, threshold-breach detection, escalation (handoff) to the SRE agent."""
import time
import numpy as np
from ..telemetry import STORE
from ..config import KPI_TARGETS
from .. import faults

WINDOW = 30
MIN_SAMPLES = 12
THRESHOLDS = {   # alert_type -> (description, predicate(metrics))
    "p95_latency": ("P95 latency > 2,500 ms", lambda m: m["p95"] > KPI_TARGETS["p95_latency_ms"]),
    "llm_429": ("LLM HTTP 429 rate > 10%", lambda m: m["rate_429"] > 0.10),
    "cosmos_ru_throttle": ("Cosmos DB RU/s throttling > 10% of requests", lambda m: m["rate_cosmos"] > 0.10),
    "mcp_timeout": ("MCP tool timeouts > 10% of requests", lambda m: m["rate_mcp"] > 0.10),
    "faithfulness_drop": ("Rolling faithfulness < 0.95", lambda m: m["faith"] is not None and m["faith"] < KPI_TARGETS["faithfulness"]),
}


def window_metrics(traces):
    ok = [t for t in traces if not t["blocked"]]
    n = max(len(ok), 1)
    lat = [t["latency_ms"] for t in ok if t["status"] not in ("shed",)] or [0]
    f = [t["faithfulness"] for t in ok if t.get("faithfulness") is not None and t["status"] == "ok"]
    return {"n": len(ok), "p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
            "rate_429": sum(t["status"] == "llm_429" for t in ok) / n, "rate_cosmos": sum(t["status"] == "cosmos_429" for t in ok) / n,
            "rate_mcp": sum(t["status"] == "mcp_timeout" for t in ok) / n, "error_rate": sum(t["status"] not in ("ok", "shed") for t in ok) / n,
            "faith": float(np.mean(f)) if f else None, "cache_hit": sum(t["cache_hit"] for t in ok) / n,
            "tokens_saved": 1 - sum(t["opt_tokens"] for t in ok) / max(sum(t["naive_tokens"] for t in ok), 1)}


class ObservabilityAgent:
    name = "observability"

    def __init__(self):
        self.ticks = 0
        self.last_seen_qid = None

    def tick(self):
        """Evaluate the rolling window against thresholds; open an incident + handoff to SRE on breach."""
        self.ticks += 1
        traces = STORE.recent_traces(WINDOW)
        if len(traces) < MIN_SAMPLES:
            return None
        m = window_metrics(traces)
        STORE.set_status("observability", "monitoring", f"window={len(traces)} p95={m['p95']:.0f}ms err={m['error_rate']:.0%} faith={m['faith'] or 1:.3f}")
        st = STORE.state
        for alert, (desc, pred) in THRESHOLDS.items():
            if pred(m) and not STORE.open_incident_for(alert):
                # suppress breaches that are already being mitigated by an active SRE action
                if any(i["status"] in ("mitigating", "sre_verifying") for i in STORE.incidents if i["alert_type"] == alert):
                    continue
                recent_close = [i for i in STORE.incidents if i["alert_type"] == alert and i.get("resolved_at") and time.time() - i["resolved_at"] < 12]
                if recent_close:
                    continue
                inc = STORE.new_incident(alert, desc, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()})
                last = [t for t in traces if t["status"] != "ok"][-3:]
                ev = {"threshold": desc, "window_metrics": inc["metrics_at_open"], "sample_failed_traces": [{"qid": t["qid"], "status": t["status"], "latency_ms": t["latency_ms"], "error": t.get("error"), "stage_ms": t["stage_ms"]} for t in last],
                      "system_state": {"max_hops": st.max_hops, "model": st.model, "breaker": st.breaker, "ru_scaled": st.ru_scaled, "mcp_retry": st.mcp_retry}}
                STORE.event("observability", "alert", f"THRESHOLD BREACH [{inc['id']}] {desc} (observed p95={m['p95']:.0f}ms, err={m['error_rate']:.0%}, faith={m['faith']})", incident=inc["id"])
                STORE.alerts.append({"ts": time.time(), "incident": inc["id"], "type": alert, "truth": list(faults.ACTIVE)})
                inc["status"] = "escalated_sre"; inc["owner"] = "sre"; inc["handoff_sre_at"] = time.time()
                STORE.handoff("observability", "sre", inc, f"{desc} — requesting runbook remediation", ev)
        return m

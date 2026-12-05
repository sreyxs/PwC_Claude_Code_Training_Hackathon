"""SRE agent: runbook lookup -> execute remediation -> verify -> resolve, or escalate to RCA. Also the circuit-breaker controller."""
import time
from ..telemetry import STORE, ACTIONS
from .. import config, faults
from ..token_opt import CACHE
from .observability import THRESHOLDS, window_metrics, WINDOW

VERIFY_AFTER_QUERIES = 14
BREAKER_COOLDOWN = 12


class SREAgent:
    name = "sre"

    def __init__(self, on_escalate=None):
        self.on_escalate = on_escalate    # callback(incident, handoff) -> starts RCA
        self.pending = {}                 # incident id -> trace-count at action time
        self.healthy_ticks = 0

    # ---- actions
    def apply(self, action, inc):
        st = STORE.state
        if action == "reduce_hops": st.max_hops = 1
        elif action == "fallback_model": st.model = config.FALLBACK_MODEL
        elif action == "open_circuit_breaker": st.breaker, st.breaker_opened_at = "open", time.time()
        elif action == "scale_ru": st.ru_scaled = True
        elif action == "retry_backoff_mcp": st.mcp_retry = True
        elif action == "flush_cache": CACHE.flush(); st.cache_flushed_at = time.time()
        else:
            return False
        st.changed_at = time.time()
        inc["actions"].append({"ts": time.time(), "action": action})
        STORE.event("sre", "action", f"[{inc['id']}] executed `{action}` — {ACTIONS[action]}", incident=inc["id"])
        return True

    def restore_defaults(self):
        st = STORE.state
        st.max_hops, st.model, st.ru_scaled, st.mcp_retry, st.breaker, st.cache_flushed_at = 2, config.PRIMARY_MODEL, False, False, "closed", 0
        STORE.event("sre", "action", "restored default configuration (hops=2, primary model, breaker closed)")

    # ---- incident handling
    def handle(self, inc):
        STORE.set_status("sre", "investigating", f"{inc['id']} {inc['alert_type']}")
        inc["status"] = "sre_investigating"
        entry = STORE.runbook.get(inc["alert_type"])
        inc["runbook_hit"] = bool(entry)
        STORE.event("sre", "thought", f"[{inc['id']}] checking runbook for `{inc['alert_type']}` → {'FOUND: ' + entry['action'] if entry else 'NO ENTRY'}", incident=inc["id"])
        if entry and self.apply(entry["action"], inc):
            inc["status"] = "mitigating"; inc["mitigated_at"] = None; inc["action_ts"] = time.time()
            self.pending[inc["id"]] = len(STORE.traces)
            return
        # no runbook entry: attempt safe generic debug (inspect failure signature) — only latency is generically debuggable
        if inc["alert_type"] == "p95_latency":
            STORE.event("sre", "thought", f"[{inc['id']}] no runbook entry; debugging: stage latency points to graph traversal → trying hop throttle", incident=inc["id"])
            self.apply("reduce_hops", inc)
            inc["status"] = "mitigating"; inc["action_ts"] = time.time(); self.pending[inc["id"]] = len(STORE.traces)
            return
        self.escalate(inc, "no runbook entry and no safe automated debug path")

    def escalate(self, inc, reason):
        inc["status"] = "escalated_rca"; inc["owner"] = "rca"; inc["escalated_at"] = time.time()
        ev = {"reason": reason, "actions_tried": inc["actions"], "alert": inc["alert_type"], "metrics_at_open": inc["metrics_at_open"]}
        h = STORE.handoff("sre", "rca", inc, f"Unresolved: {reason}. Requesting root-cause reconstruction.", ev, inc["actions"])
        self.pending.pop(inc["id"], None)
        if self.on_escalate:
            self.on_escalate(inc, h)

    # ---- periodic
    def tick(self):
        st = STORE.state
        now = time.time()
        # circuit-breaker state machine
        if st.breaker == "open" and now - st.breaker_opened_at > BREAKER_COOLDOWN:
            st.breaker = "half_open"
            STORE.event("sre", "action", "circuit breaker → HALF-OPEN (probing)")
        elif st.breaker == "half_open":
            tr = [t for t in STORE.recent_traces(8) if t["ts"] > st.changed_at]
            if len(tr) >= 6:
                bad = sum(t["status"] not in ("ok",) for t in tr) / len(tr)
                st.breaker = "closed" if bad < 0.3 else "open"
                st.breaker_opened_at = now
                STORE.event("sre", "action", f"circuit breaker probe → {st.breaker.upper()} (error rate {bad:.0%})")
                st.changed_at = now
        # handle new handoffs addressed to SRE
        for h in list(STORE.handoffs):
            if h.to == "sre" and h.status == "sent":
                h.status = "received"
                inc = next(i for i in STORE.incidents if i["id"] == h.incident)
                self.handle(inc)
        # verify mitigation
        for inc in STORE.incidents:
            if inc["status"] in ("mitigating",) and inc["id"] in self.pending:
                new = len(STORE.traces) - self.pending[inc["id"]]
                if new >= VERIFY_AFTER_QUERIES:
                    ok_traces = [t for t in STORE.recent_traces(new) if t["ts"] > inc["action_ts"]]
                    m = window_metrics(ok_traces[-WINDOW:])
                    pred = THRESHOLDS[inc["alert_type"]][1]
                    breached = pred(m) and m["n"] >= 8
                    if not breached:
                        inc["status"] = "resolved"; inc["resolved_at"] = now; inc["mitigated_at"] = now; self.pending.pop(inc["id"])
                        STORE.event("sre", "resolved", f"[{inc['id']}] mitigation verified (p95={m['p95']:.0f}ms err={m['error_rate']:.0%} faith={m['faith']}) → RESOLVED in {now - inc['opened_at']:.0f}s", incident=inc["id"])
                    else:
                        STORE.event("sre", "thought", f"[{inc['id']}] mitigation insufficient (p95={m['p95']:.0f}ms err={m['error_rate']:.0%}) → escalate", incident=inc["id"])
                        self.escalate(inc, f"runbook action {inc['actions'][-1]['action']} did not clear the breach")
        busy = [i for i in STORE.incidents if i["status"] in ("sre_investigating", "mitigating")]
        STORE.set_status("sre", "mitigating" if busy else "standby", ", ".join(i["id"] for i in busy))
        # restore defaults once no fault, no open sre incidents, stable
        degraded = st.max_hops != 2 or st.model != config.PRIMARY_MODEL or st.ru_scaled or st.mcp_retry or st.cache_flushed_at
        if degraded and not faults.ACTIVE and not busy and st.breaker == "closed":
            self.healthy_ticks += 1
            if self.healthy_ticks > 8:
                self.restore_defaults(); self.healthy_ticks = 0
        else:
            self.healthy_ticks = 0

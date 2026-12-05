"""RCA agent: reconstructs the incident from telemetry, asks Sonnet 5.5 for a root-cause hypothesis (JSON), renders a markdown RCA
report, and forwards a proposal to the human-in-the-loop queue."""
import json, re, time, threading
from collections import Counter
import numpy as np
from ..telemetry import STORE, ACTIONS
from .. import llm, config
from ..config import ROOT
from ..mcp_servers import TELEMETRY

CATEGORIES = {
    "load_spike": "Sustained traffic surge saturating graph traversal / synthesis capacity",
    "llm_rate_limit": "LLM provider rate limiting (HTTP 429)",
    "cosmos_ru_throttle": "Cosmos DB provisioned RU/s exhausted (HTTP 429 from the graph store)",
    "mcp_tool_timeout": "MCP tool/server timeouts (terminology or graph connector)",
    "stale_cache": "Stale or corrupted semantic/subgraph cache serving ungrounded context",
    "unknown": "Cause cannot be determined from available telemetry",
}
ALERT_TO_ACTION_HINT = {k: v for k, v in ACTIONS.items()}

SYSTEM = """You are the Root Cause Analysis agent of an enterprise healthcare Graph RAG platform (LangGraph + Cosmos graph + Redis cache + LLM).
You receive an incident handoff plus reconstructed telemetry evidence. Infer the single most likely root cause ONLY from the evidence.
Return STRICT JSON (no prose, no code fences) with keys:
root_cause_category: one of %s
confidence: number 0-1
summary: 2 sentences
timeline: list of 4-6 short strings (chronological reconstruction citing evidence)
contributing_factors: list of strings
remediation_steps: list of 3-5 concrete steps
proposed_runbook_action: one of %s
runbook_note: one sentence the SRE agent can reuse as a runbook entry
hypotheses: list of 2-3 objects {hypothesis, likelihood(0-1), evidence_for, evidence_against}""" % (list(CATEGORIES), list(ACTIONS))


def build_evidence(inc, handoff):
    t_open = inc["opened_at"]
    tr = [t for t in STORE.recent_traces(200) if t["ts"] >= t_open - 40]
    before = [t for t in tr if t["ts"] < t_open]
    after = [t for t in tr if t["ts"] >= t_open]
    def stage_mean(ts):
        keys = {"retrieve", "llm", "cache"}
        return {k: round(float(np.mean([t["stage_ms"].get(k, 0) for t in ts])), 1) for k in keys} if ts else {}
    status = Counter(t["status"] for t in tr)
    errs = Counter(t.get("error") for t in tr if t.get("error"))
    sample = [{"qid": t["qid"], "status": t["status"], "latency_ms": t["latency_ms"], "cache_hit": t["cache_hit"], "faith": t["faithfulness"], "error": t.get("error"), "answer_excerpt": (t.get("answer") or "")[:90]}
              for t in tr if t["status"] != "ok" or (t.get("faithfulness") or 1) < 0.95][-6:]
    mcp = TELEMETRY.call_tool("query_metrics", last_n=60)["result"]
    cache_faith = {"hit": [t["faithfulness"] for t in tr if t["cache_hit"] and t["faithfulness"] is not None], "miss": [t["faithfulness"] for t in tr if not t["cache_hit"] and t["faithfulness"] is not None]}
    return {"incident": {"id": inc["id"], "alert": inc["alert_type"], "detail": inc["detail"], "opened_s_ago": round(time.time() - t_open)},
            "handoff_from_sre": {"summary": handoff.summary, "evidence": handoff.evidence},
            "status_counts": dict(status), "error_signatures": dict(errs),
            "stage_latency_ms_before_vs_after": {"before": stage_mean(before), "after": stage_mean(after)},
            "latency_p95_before_after": [round(float(np.percentile([t["latency_ms"] for t in x], 95)), 0) if x else None for x in (before, after)],
            "faithfulness_mean_cache_hit_vs_miss": [round(float(np.mean(v)), 3) if v else None for v in (cache_faith["hit"], cache_faith["miss"])],
            "cache_hit_ratio_window": round(sum(t["cache_hit"] for t in tr) / max(len(tr), 1), 2),
            "system_state": {"max_hops": STORE.state.max_hops, "model": STORE.state.model, "breaker": STORE.state.breaker, "ru_scaled": STORE.state.ru_scaled, "mcp_retry": STORE.state.mcp_retry},
            "failed_trace_samples": sample, "telemetry_mcp_rows_reviewed": len(mcp)}


def heuristic(ev):
    c = ev["error_signatures"]
    if c.get("llm_429"): cat = "llm_rate_limit"
    elif c.get("cosmos_429"): cat = "cosmos_ru_throttle"
    elif c.get("mcp_timeout"): cat = "mcp_tool_timeout"
    elif (ev["faithfulness_mean_cache_hit_vs_miss"][0] or 1) < 0.95: cat = "stale_cache"
    else: cat = "load_spike"
    act = {"llm_rate_limit": "fallback_model", "cosmos_ru_throttle": "scale_ru", "mcp_tool_timeout": "retry_backoff_mcp", "stale_cache": "flush_cache", "load_spike": "reduce_hops"}[cat]
    return {"root_cause_category": cat, "confidence": 0.5, "summary": "Heuristic fallback (LLM unavailable).", "timeline": [], "contributing_factors": [], "remediation_steps": [ACTIONS[act]],
            "proposed_runbook_action": act, "runbook_note": CATEGORIES[cat], "hypotheses": []}


def render_markdown(inc, ev, r, t_secs):
    L = [f"# Root Cause Analysis — {inc['id']} ({inc['alert_type']})", "",
         f"- **Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}  |  **Analysis time:** {t_secs:.1f}s  |  **Model:** {config.PRIMARY_MODEL}",
         f"- **Detected by:** Observability agent → **Escalated by:** SRE agent ({ev['handoff_from_sre']['summary']})",
         f"- **Root-cause category:** `{r['root_cause_category']}` — {CATEGORIES.get(r['root_cause_category'], '')}  (confidence {r.get('confidence', 0):.0%})", "",
         "## Summary", r.get("summary", ""), "", "## Reconstructed timeline"] + [f"1. {x}" for x in r.get("timeline", [])]
    L += ["", "## Evidence", f"- Status counts: `{ev['status_counts']}`", f"- Error signatures: `{ev['error_signatures']}`",
          f"- P95 latency before/after: `{ev['latency_p95_before_after']}` ms", f"- Stage latency before vs after: `{ev['stage_latency_ms_before_vs_after']}`",
          f"- Faithfulness (cache hit vs miss): `{ev['faithfulness_mean_cache_hit_vs_miss']}`", "", "## Contributing factors"] + [f"- {x}" for x in r.get("contributing_factors", [])]
    L += ["", "## Hypotheses"] + [f"- **{h.get('hypothesis')}** (likelihood {h.get('likelihood')}): for — {h.get('evidence_for')}; against — {h.get('evidence_against')}" for h in r.get("hypotheses", [])]
    L += ["", "## Remediation steps"] + [f"{i}. {x}" for i, x in enumerate(r.get("remediation_steps", []), 1)]
    L += ["", "## Proposed runbook entry (pending human approval)", f"- alert: `{inc['alert_type']}` → action: `{r['proposed_runbook_action']}` — {r.get('runbook_note', '')}"]
    return "\n".join(L)


class RCAAgent:
    name = "rca"

    def run_async(self, inc, handoff):
        threading.Thread(target=self.run, args=(inc, handoff), daemon=True).start()

    def run(self, inc, handoff):
        t0 = time.time()
        handoff.status = "received"
        STORE.set_status("rca", "analyzing", inc["id"])
        STORE.event("rca", "thought", f"[{inc['id']}] reconstructing scenario from telemetry (traces, stage latencies, error signatures, SRE actions)", incident=inc["id"])
        inc["status"] = "rca_analyzing"
        ev = build_evidence(inc, handoff)
        try:
            r = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps(ev, default=str)}], temperature=0.0, max_tokens=4000, effort="medium")
            m = re.search(r"\{.*\}", r["text"], re.S)
            res = json.loads(m.group(0))
            if res.get("proposed_runbook_action") not in ACTIONS:
                res["proposed_runbook_action"] = heuristic(ev)["proposed_runbook_action"]
            llm_ok, toks = True, r["prompt_tokens"] + r["completion_tokens"]
        except Exception as e:
            STORE.event("rca", "thought", f"LLM analysis failed ({str(e)[:80]}); using heuristic fallback", incident=inc["id"])
            res, llm_ok, toks = heuristic(ev), False, 0
        secs = time.time() - t0
        md = render_markdown(inc, ev, res, secs)
        rep = {"incident": inc["id"], "ts": time.time(), "analysis_s": secs, "result": res, "markdown": md, "evidence": ev, "llm": llm_ok, "tokens": toks}
        inc["rca"] = rep
        STORE.rca_reports.append(rep)
        try:
            with open(ROOT / "docs" / "RCA_report.md", "a") as f:
                f.write(md + "\n\n---\n\n")
        except Exception:
            pass
        item = {"id": f"HR-{len(STORE.human_queue) + 1:03d}", "incident": inc["id"], "alert_type": inc["alert_type"], "hypothesis": res["root_cause_category"],
                "action": res["proposed_runbook_action"], "note": res.get("runbook_note", ""), "status": "pending", "created": time.time(), "report": md}
        STORE.human_queue.append(item)
        inc["status"] = "awaiting_human"; inc["owner"] = "human"
        STORE.handoff("rca", "human", inc, f"Hypothesis `{res['root_cause_category']}` ({res.get('confidence', 0):.0%}); proposed runbook action `{res['proposed_runbook_action']}`", {"report_id": item["id"]})
        STORE.set_status("rca", "idle", "")
        STORE.set_status("human", "review requested", item["id"])

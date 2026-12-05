"""Shared telemetry store: traces, system state (SRE-controlled), incidents, handoffs, agent events, runbook."""
import json, threading, time, itertools
from collections import deque
from dataclasses import dataclass, field, asdict
from . import config
from .config import DATA_DIR

RUNBOOK_PATH = DATA_DIR / "runbook.json"
ACTIONS = {
    "reduce_hops": "Throttle max_hops to 1",
    "fallback_model": "Route LLM calls to the fallback model",
    "open_circuit_breaker": "Open circuit breaker (shed load for cooldown)",
    "scale_ru": "Scale Cosmos DB RU/s (autoscale max)",
    "retry_backoff_mcp": "Enable MCP retry with exponential backoff + secondary replica",
    "flush_cache": "Flush semantic cache and rebuild subgraphs from source",
}
DEFAULT_RUNBOOK = {
    "p95_latency": {"action": "reduce_hops", "note": "Latency spike under load: throttle graph traversal to 1 hop.", "source": "seed"},
    "llm_429": {"action": "fallback_model", "note": "OpenRouter/LLM HTTP 429: route to fallback model.", "source": "seed"},
}


@dataclass
class SysState:
    max_hops: int = 2
    model: str = config.PRIMARY_MODEL
    breaker: str = "closed"            # closed | open | half_open
    breaker_opened_at: float = 0.0
    ru_scaled: bool = False
    mcp_retry: bool = False
    cache_flushed_at: float = 0.0
    changed_at: float = 0.0


@dataclass
class Handoff:
    id: str
    ts: float
    frm: str
    to: str
    incident: str
    summary: str
    evidence: dict = field(default_factory=dict)
    actions_tried: list = field(default_factory=list)
    status: str = "sent"


class Store:
    def __init__(self):
        self.lock = threading.RLock()
        self.traces = deque(maxlen=3000)
        self.state = SysState()
        self.incidents = []          # dicts
        self.handoffs = []           # Handoff
        self.events = deque(maxlen=600)   # agent live feed
        self.faults_log = []         # ground truth injected faults (synthetic)
        self.human_queue = []        # pending reviews
        self.rca_reports = []
        self.alerts = []
        self._qid = itertools.count(1)
        self._iid = itertools.count(1)
        self._hid = itertools.count(1)
        self.t0 = time.time()
        self.runbook = self._load_runbook()
        self.agent_status = {a: {"state": "idle", "since": time.time(), "task": ""} for a in ("observability", "sre", "rca", "red_team", "human")}

    # ---- runbook
    def _load_runbook(self):
        if RUNBOOK_PATH.exists():
            return json.loads(RUNBOOK_PATH.read_text())
        RUNBOOK_PATH.write_text(json.dumps(DEFAULT_RUNBOOK, indent=2))
        return dict(DEFAULT_RUNBOOK)

    def save_runbook(self, rb):
        with self.lock:
            self.runbook = rb
            RUNBOOK_PATH.write_text(json.dumps(rb, indent=2))

    def reset_runbook(self):
        self.save_runbook(json.loads(json.dumps(DEFAULT_RUNBOOK)))

    # ---- helpers
    def next_qid(self):
        return f"Q{next(self._qid):05d}"

    def add_trace(self, tr):
        with self.lock:
            self.traces.append(tr)
        with open(DATA_DIR / "traces.jsonl", "a") as f:
            f.write(json.dumps({k: v for k, v in tr.items() if k != "answer"}, default=str) + "\n")

    def recent_traces(self, n=50, mode=None):
        with self.lock:
            t = [x for x in self.traces if mode is None or x.get("mode") == mode]
            return t[-n:]

    def event(self, agent, kind, text, **extra):
        with self.lock:
            self.events.append({"ts": time.time(), "agent": agent, "kind": kind, "text": text, **extra})

    def set_status(self, agent, state, task=""):
        with self.lock:
            self.agent_status[agent] = {"state": state, "since": time.time(), "task": task}

    def new_incident(self, alert_type, detail, metrics):
        with self.lock:
            inc = {"id": f"INC-{next(self._iid):03d}", "alert_type": alert_type, "detail": detail, "opened_at": time.time(),
                   "status": "open", "owner": "observability", "metrics_at_open": metrics, "actions": [], "mitigated_at": None,
                   "resolved_at": None, "escalated_at": None, "rca": None, "fault_id": None, "runbook_hit": None}
            self.incidents.append(inc)
            return inc

    def handoff(self, frm, to, inc, summary, evidence=None, actions=None):
        with self.lock:
            h = Handoff(f"HO-{next(self._hid):03d}", time.time(), frm, to, inc["id"], summary, evidence or {}, actions or [])
            self.handoffs.append(h)
        self.event(frm, "handoff", f"{h.id} → {to}: {summary}", incident=inc["id"])
        return h

    def open_incident_for(self, alert_type):
        with self.lock:
            return next((i for i in self.incidents if i["alert_type"] == alert_type and i["status"] not in ("closed", "resolved")), None)


STORE = Store()

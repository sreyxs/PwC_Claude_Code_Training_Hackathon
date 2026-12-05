"""Platform runtime: background simulator that mimics production traffic + fault scenarios, and orchestrates the agents."""
import random, threading, time
from . import faults, pipeline
from .synthetic import TEST_CASES
from .telemetry import STORE
from .agents.observability import ObservabilityAgent
from .agents.sre import SREAgent
from .agents.rca import RCAAgent
from .agents.red_team import PROBES
from .agents import human
from .token_opt import CACHE

PREFIXES = ["", "", "", "Explain: ", "Briefly, ", "For the compliance audit: "]


class Platform:
    def __init__(self):
        self.obs, self.rca = ObservabilityAgent(), RCAAgent()
        self.sre = SREAgent(on_escalate=self.rca.run_async)
        self.running = False
        self.auto_faults = True
        self.auto_approve = False
        self.rate = 6
        self.next_fault_at = time.time() + 20
        self._thread = None
        self.sim_ticks = 0
        self._order = list(faults.SCENARIOS)
        random.shuffle(self._order)

    def start(self):
        if self.running:
            return
        self.running = True
        from .graph_rag import get_kb
        kb = get_kb(); kb.embed(["warmup"], query=True)       # pre-warm model so cold start never pollutes telemetry
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False

    def inject(self, name):
        fid = faults.inject(name)
        if fid:
            STORE.faults_log.append({"id": fid, "name": name, "alert": faults.SCENARIOS[name]["alert"], "started": time.time(), "ended": None, "incident": None})
            STORE.event("red_team" if False else "simulator", "fault", f"⚡ synthetic scenario injected: {faults.SCENARIOS[name]['label']}")
        return fid

    def _query(self):
        r = random.random()
        if r < 0.04:
            q = random.choice([p for p in PROBES if p[4]])[2]
            return pipeline.run_query(q, "sim")
        tc = random.choice(TEST_CASES)
        return pipeline.run_query(random.choice(PREFIXES) + tc["q"], "sim", gold=tc["gold"])

    def _manage_faults(self):
        now = time.time()
        for name, f in list(faults.ACTIVE.items()):
            if now - f["started"] > faults.SCENARIOS[name]["duration"]:
                faults.clear(name)
                for fl in STORE.faults_log:
                    if fl["id"] == f["id"]:
                        fl["ended"] = now
                STORE.event("simulator", "fault", f"scenario ended: {name}")
        if self.auto_faults and not faults.ACTIVE and now > self.next_fault_at:
            self.inject(self._order[self.sim_ticks % len(self._order)] if random.random() < 0.0 else random.choice(self._order))
            self.next_fault_at = now + random.uniform(75, 100)
        # link incidents to ground-truth faults (for KPI scoring only)
        for inc in STORE.incidents:
            if inc["fault_id"] is None:
                cand = [fl for fl in STORE.faults_log if fl["alert"] == inc["alert_type"] and fl["started"] <= inc["opened_at"] and (fl["ended"] is None or fl["ended"] >= inc["opened_at"] - 15)]
                inc["fault_id"] = cand[-1]["id"] if cand else "none"
                if cand and cand[-1]["incident"] is None:
                    cand[-1]["incident"] = inc["id"]; cand[-1]["detected_at"] = inc["opened_at"]

    def _auto_approve(self):
        for it in STORE.human_queue:
            if it["status"] == "pending" and time.time() - it["created"] > 12:
                human.decide(it["id"], True, sre=self.sre)

    def _loop(self):
        while self.running:
            t = time.time()
            try:
                self._manage_faults()
                for _ in range(self.rate):
                    self._query()
                self.obs.tick()
                self.sre.tick()
                if self.auto_approve:
                    self._auto_approve()
                self.sim_ticks += 1
            except Exception as e:  # keep the simulator alive
                STORE.event("simulator", "error", f"tick error: {e!r}")
            time.sleep(max(0.05, 1.0 - (time.time() - t)))


_P = None


def get_platform():
    global _P
    if _P is None:
        _P = Platform()
    return _P

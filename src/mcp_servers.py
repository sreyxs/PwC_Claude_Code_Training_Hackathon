"""Three MCP-style servers exposing standardized tool interfaces (list_tools / call_tool, JSON-RPC-shaped).
They run in-process here; each can be wrapped by the official `mcp` SDK stdio/SSE transport unchanged.
Fault hooks let the simulator inject timeouts / throttling that the SRE + RCA agents must handle."""
import time, random, threading
from .graph_rag import get_kb, RESOLVER
from . import synthetic as syn

FAULTS = {"mcp_timeout": False, "cosmos_throttle": False}   # toggled by simulator
FAULT_LOCK = threading.Lock()


class MCPTimeout(Exception):
    pass


class CosmosThrottled(Exception):
    """HTTP 429 / RU/s exhausted."""


class MCPServer:
    name = "mcp-base"
    tools: dict = {}

    def list_tools(self):
        return [{"name": n, "description": (f.__doc__ or "").strip()} for n, f in self.tools.items()]

    def call_tool(self, tool, **kw):
        t0 = time.time()
        res = self.tools[tool](**kw)
        return {"server": self.name, "tool": tool, "result": res, "latency_ms": (time.time() - t0) * 1000}


class ClinicalTerminologyServer(MCPServer):
    name = "mcp-clinical-terminology"

    def __init__(self):
        self.tools = {"lookup_code": self.lookup_code, "normalize_entity": self.normalize_entity}

    def lookup_code(self, text: str):
        """ICD-10 / RxNorm code lookup for a term."""
        if FAULTS["mcp_timeout"]:
            raise MCPTimeout(f"{self.name} timed out after 3000ms")
        out = []
        for e in RESOLVER.resolve(text):
            n, typ, aliases, _ = syn.ENTITIES[e]
            code = e.split(":")[1] if e.startswith("ICD") else next((a.split()[1] for a in aliases if a.startswith("rxnorm")), None)
            out.append({"canonical_id": e, "name": n, "type": typ, "code": code})
        return out

    def normalize_entity(self, text: str):
        """Brand/generic/code -> canonical node id."""
        return RESOLVER.resolve(text)


class CosmosGraphServer(MCPServer):
    name = "mcp-azure-cosmos-graph"

    def __init__(self):
        self.tools = {"traverse": self.traverse, "gremlin": self.gremlin}

    def traverse(self, seeds: list, max_hops: int = 2, top_k: int = 15):
        """Subgraph traversal (Gremlin-equivalent) partitioned by hospital_tenant_id."""
        if FAULTS["cosmos_throttle"]:
            raise CosmosThrottled("429 RequestRateTooLarge: RU/s exhausted on hospital_tenant_001")
        if FAULTS["mcp_timeout"] and random.random() < 0.3:
            raise MCPTimeout(f"{self.name} timed out after 3000ms")
        return get_kb().traverse(seeds, max_hops, top_k)

    def gremlin(self, entity: str):
        """g.V(entity).bothE() equivalent."""
        kb = get_kb()
        return [e for e in kb.triples if entity in (e["head"], e["tail"])]


class TelemetryStoreServer(MCPServer):
    name = "mcp-telemetry-store"

    def __init__(self, store=None):
        self.store = store
        self.tools = {"query_metrics": self.query_metrics, "query_incidents": self.query_incidents}

    def _s(self):
        from .telemetry import STORE
        return STORE

    def query_metrics(self, last_n: int = 50):
        """Recent query traces."""
        return [{k: v for k, v in t.items() if k != "answer"} for t in self._s().recent_traces(last_n)]

    def query_incidents(self):
        """All incidents."""
        return self._s().incidents


CLINICAL = ClinicalTerminologyServer()
COSMOS = CosmosGraphServer()
TELEMETRY = TelemetryStoreServer()
SERVERS = {s.name: s for s in (CLINICAL, COSMOS, TELEMETRY)}

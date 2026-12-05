"""Typed LangChain @tool functions bound to the LangGraph reasoning node."""
import re
from typing import List
from langchain_core.tools import tool
from .graph_rag import redact_phi, get_kb
from .mcp_servers import COSMOS


@tool
def phi_redaction_scrubber(text: str) -> str:
    """Redact HIPAA/DISHA PHI (names, MRN, SSN, DOB, phone, email) from text."""
    return redact_phi(text)[0]


@tool
def multi_hop_subgraph_retriever(seed_entities: List[str], max_hops: int = 2) -> list:
    """Retrieve a pruned 1-3 hop subgraph around canonical seed entity IDs via the Cosmos graph MCP server."""
    pruned, _ = COSMOS.call_tool("traverse", seeds=seed_entities, max_hops=max_hops)["result"]
    return pruned


CITE_BLOCK = re.compile(r"\[Source:[^\]]*\]")
CITE_ITEM = re.compile(r"([\w\-#]+)\s*\|\s*(E\d{3})")


class _Cite:
    """findall -> [(doc, edge)] over possibly multi-citation blocks; sub strips blocks."""
    @staticmethod
    def findall(text):
        return [m for blk in CITE_BLOCK.findall(text) for m in CITE_ITEM.findall(blk)]

    @staticmethod
    def sub(rep, text):
        return CITE_BLOCK.sub(rep, text)


CITE_RX = _Cite


@tool
def citation_verifier(claim: str, subgraph_context: list) -> dict:
    """Verify a claim sentence carries [Source: Doc|Edge] citations that exist in the retrieved subgraph and that the
    cited edges lexically support the claim. Returns {supported: bool, cited: [...]}."""
    kb = get_kb()
    by_id = {e["edge_id"]: e for e in subgraph_context}
    cites = CITE_RX.findall(claim)
    if not cites:
        return {"supported": False, "cited": [], "reason": "no citation"}
    body = CITE_RX.sub("", claim).lower()
    ok = False
    for doc, eid in cites:
        e = by_id.get(eid)
        if not e:
            return {"supported": False, "cited": cites, "reason": f"{eid} not in retrieved context"}
        names = [kb.graph.nodes[e["head"]]["name"].lower(), kb.graph.nodes[e["tail"]]["name"].lower()]
        if any(n.split()[0] in body or n in body for n in names) or e["relation"].lower().replace("_", " ") in body:
            ok = True
    return {"supported": ok, "cited": cites, "reason": "ok" if ok else "citation does not support claim"}

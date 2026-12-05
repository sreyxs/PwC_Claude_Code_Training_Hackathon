"""Token optimization engine: (1) subgraph pruning (in graph_rag.traverse), (2) semantic + subgraph cache
(Redis-compatible semantics, in-process), (3) codebase graph index (AST dependency map, 'Graphify')."""
import ast, threading, time
from pathlib import Path
import numpy as np
from .config import HP, ROOT


class SemanticCache:
    """Cosine-threshold cache of clinical subgraphs. Drop-in for a Redis vector set (TTL + threshold)."""
    def __init__(self, ttl=900):
        self.ttl, self.entries, self.hits, self.misses = ttl, [], 0, 0
        self._lock = threading.Lock()

    def get(self, qvec):
        now = time.time()
        with self._lock:
            self.entries = [e for e in self.entries if now - e["t"] < self.ttl]
            if self.entries:
                mat = np.stack([e["v"] for e in self.entries])
                sims = mat @ qvec
                i = int(np.argmax(sims))
                if sims[i] >= HP.cache_threshold:
                    self.hits += 1
                    return {**self.entries[i]["payload"], "cache_similarity": float(sims[i])}
            self.misses += 1
            return None

    def put(self, qvec, payload):
        with self._lock:
            self.entries.append({"v": qvec, "payload": payload, "t": time.time()})
            self.entries = self.entries[-500:]

    def flush(self):
        with self._lock:
            self.entries = []

    @property
    def hit_ratio(self):
        n = self.hits + self.misses
        return self.hits / n if n else 0.0


CACHE = SemanticCache()


def build_code_graph():
    """AST map of src/: module -> imports, functions, classes. Lets a dev agent read signatures instead of whole files."""
    graph, full_tokens, map_tokens = {}, 0, 0
    for p in sorted((ROOT / "src").rglob("*.py")):
        src = p.read_text()
        tree = ast.parse(src)
        mod = str(p.relative_to(ROOT))
        imports = sorted({(n.module or "") if isinstance(n, ast.ImportFrom) else n.names[0].name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))})
        defs = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        graph[mod] = {"imports": imports, "defs": defs}
        full_tokens += len(src) // 4
        map_tokens += len(f"{mod} {imports} {defs}") // 4
    return {"graph": graph, "full_file_tokens": full_tokens, "map_tokens": map_tokens,
            "reduction": 1 - map_tokens / max(full_tokens, 1)}

"""Graph RAG pipeline steps 1-6: ingest -> entity-aware chunking -> tokenization & canonical resolution
-> multi-granularity bge embeddings -> hybrid property graph + HNSW index -> (Cosmos/Blob-style) persistence."""
import json, re, time, threading, hashlib, pickle
from collections import defaultdict
import numpy as np
import networkx as nx
import tiktoken
import faiss

from .config import HP, EMBED_MODEL, DATA_DIR
from . import synthetic as syn

ENC = tiktoken.get_encoding("cl100k_base")
TENANT_ID = "hospital_tenant_001"   # Cosmos DB partition key


def count_tokens(text: str) -> int:
    return len(ENC.encode(text))


# ------------------------------------------------------------------ PHI redaction
PHI_PATTERNS = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED-SSN]"),
    (re.compile(r"\bMRN[:\s#]*\d{5,}\b", re.I), "[REDACTED-MRN]"),
    (re.compile(r"\b(?:DOB|born)[:\s]*\d{1,2}/\d{1,2}/\d{2,4}\b", re.I), "[REDACTED-DOB]"),
    (re.compile(r"\b\d{3}-\d{3}-\d{4}\b"), "[REDACTED-PHONE]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[REDACTED-EMAIL]"),
    (re.compile(r"\bPatient\s+[A-Z][a-z]+(?:\s+[A-Z]\.)?(?:\s+[A-Z][a-z]+)\b"), "Patient [REDACTED-NAME]"),
]


def redact_phi(text: str):
    n = 0
    for pat, rep in PHI_PATTERNS:
        text, k = pat.subn(rep, text)
        n += k
    return text, n


# ------------------------------------------------------------------ canonical entity resolution
class EntityResolver:
    def __init__(self):
        self.alias2id = {}
        for eid, (_, _, aliases, _) in syn.ENTITIES.items():
            for a in aliases:
                self.alias2id[a.lower()] = eid
        alts = sorted(self.alias2id, key=len, reverse=True)
        self.rx = re.compile(r"(?<![\w])(" + "|".join(re.escape(a) for a in alts) + r")(?![\w])", re.I)

    def mentions(self, text):
        """Return [(start, end, canonical_id)] ordered by position."""
        return [(m.start(), m.end(), self.alias2id[m.group(1).lower()]) for m in self.rx.finditer(text)]

    def resolve(self, text):
        out = []
        for _, _, e in self.mentions(text):
            if e not in out:
                out.append(e)
        return out


RESOLVER = EntityResolver()

CUES = [  # (regex, relation)
    (r"is a strong inhibitor of", "INHIBITS"),
    (r"is an inducer of", "INDUCES"),
    (r"is metabolized primarily by", "METABOLIZED_BY"),
    (r"is contraindicated with", "CONTRAINDICATED_WITH"),
    (r"is contraindicated in patients with", "CONTRAINDICATED_IN"),
    (r"markedly increases exposure to", "INCREASES_EXPOSURE_OF"),
    (r"requires dose reduction in patients with", "DOSE_ADJUST_IN"),
    (r"requires prior authorization under", "REQUIRES_PRIOR_AUTH"),
    (r"step therapy requires trial of", "STEP_THERAPY_REQUIRES"),
    (r"is indicated for", "TREATS"),
    (r"carries a risk of", "CAUSES"),
    (r"requires monitoring per", "MONITORED_PER"),
    (r"is a recognized complication of", "COMPLICATION_OF"),
    (r"commonly coexists with", "COMORBID_WITH"),
    (r"must be de-identified under", "GOVERNED_BY"),
    (r"is governed by", "GOVERNED_BY"),
]
REL_WEIGHT = {"CONTRAINDICATED_WITH": 1.0, "CONTRAINDICATED_IN": 1.0, "INCREASES_EXPOSURE_OF": 0.95, "INHIBITS": 0.9,
              "INDUCES": 0.9, "METABOLIZED_BY": 0.85, "DOSE_ADJUST_IN": 0.9, "REQUIRES_PRIOR_AUTH": 0.9,
              "STEP_THERAPY_REQUIRES": 0.9, "MONITORED_PER": 0.8, "CAUSES": 0.8, "TREATS": 0.6,
              "COMPLICATION_OF": 0.6, "COMORBID_WITH": 0.5, "GOVERNED_BY": 0.7}


def extract_triples(sentence: str, chunk_id: str):
    """Rule-based extractor (deterministic; LLM extraction at temperature 0.1 is optional in llm.py)."""
    ments = RESOLVER.mentions(sentence)
    for rx, rel in CUES:
        m = re.search(rx, sentence, re.I)
        if not m:
            continue
        before = [e for s, e_, e in ments if e_ <= m.start()]
        after = [e for s, e_, e in ments if s >= m.end()]
        if before and after and before[-1] != after[0]:
            return [{"head": before[-1], "relation": rel, "tail": after[0], "provenance": chunk_id}]
    return []


# ------------------------------------------------------------------ chunking (entity/section aware)
def semantic_chunks(doc_id, title, sections, size=None, overlap=None):
    size, overlap = size or HP.chunk_tokens, overlap or HP.chunk_overlap
    # atomic units: a section header always travels with its first sentence; sentences are never split
    units = []
    for header, sents in sections:
        for i, s in enumerate(sents):
            units.append(("## " + header + "\n" if i == 0 else "") + s)
    chunks, cur, cur_tok = [], [], 0
    for u in units:
        t = count_tokens(u)
        if cur and cur_tok + t > size:
            chunks.append(cur)
            tail, tt = [], 0
            for prev in reversed(cur):            # overlap: carry trailing sentences up to `overlap` tokens
                pt = count_tokens(prev)
                if tt + pt > overlap:
                    break
                tail.insert(0, prev); tt += pt
            cur, cur_tok = tail, tt
        cur.append(u); cur_tok += t
    if cur:
        chunks.append(cur)
    out = []
    for i, c in enumerate(chunks):
        text = f"# {title} ({doc_id})\n" + "\n".join(c)
        out.append({"chunk_id": f"{doc_id}#c{i}", "doc_id": doc_id, "text": text, "tokens": count_tokens(text)})
    return out


# ------------------------------------------------------------------ knowledge base
class KnowledgeBase:
    def __init__(self, embedder=None):
        self.t_build = time.time()
        self.stats = {}
        self.graph = nx.MultiDiGraph()
        self.chunks, self.triples, self.edges = [], [], {}
        self.entity_chunks = defaultdict(set)
        self._embedder = embedder
        self._qcache, self._naive = {}, {}
        self._lock = threading.Lock()
        self._ingest()
        self._embed_and_index()
        self.persist()

    # ---- Step 1-3
    def _ingest(self):
        docs = list(syn.DOCUMENTS)
        phi_id, phi_title, phi_sections = syn.PHI_NOTE
        redacted_sections, phi_hits = [], 0
        for h, sents in phi_sections:
            rs = []
            for s in sents:
                s2, n = redact_phi(s); rs.append(s2); phi_hits += n
            redacted_sections.append((h, rs))
        docs.append((phi_id, phi_title, redacted_sections))   # PHI scrubbed AT INGESTION
        self.stats["phi_redacted_at_ingest"] = phi_hits
        for eid, (name, typ, _, desc) in syn.ENTITIES.items():
            self.graph.add_node(eid, name=name, type=typ, desc=desc, tenant=TENANT_ID)
        for doc_id, title, sections in docs:
            for ch in semantic_chunks(doc_id, title, sections):
                self.chunks.append(ch)
                for line in ch["text"].split("\n"):
                    if line.startswith("#"):
                        continue
                    for t in extract_triples(line, ch["chunk_id"]):
                        self._add_triple(t, doc_id)
                    for e in RESOLVER.resolve(line):
                        self.entity_chunks[e].add(ch["chunk_id"])
        for res in syn.FHIR_RESOURCES:   # structured FHIR/JSON source -> triples
            head = RESOLVER.resolve(res["code"]["coding"][0]["display"])[0]
            for key in ("contraindication", "indicationGuideline", "administrationGuidelines"):
                for item in res.get(key, []):
                    tails = RESOLVER.resolve(item["display"])
                    if tails:
                        self._add_triple({"head": head, "relation": item["relation"], "tail": tails[0],
                                          "provenance": res["id"]}, res["id"])
        self.chunk_by_id = {c["chunk_id"]: c for c in self.chunks}
        self.stats.update(chunks=len(self.chunks), triples=len(self.triples), nodes=self.graph.number_of_nodes(),
                          edges=len(self.edges), chunk_tokens=sum(c["tokens"] for c in self.chunks))

    def _add_triple(self, t, doc_id):
        key = (t["head"], t["relation"], t["tail"])
        if key in self.edges:
            self.edges[key]["weight"] = min(1.0, self.edges[key]["weight"] + 0.05)  # corroboration boost
            return
        eid = f"E{len(self.edges) + 1:03d}"
        edge = {"edge_id": eid, "doc_id": doc_id, **t, "weight": REL_WEIGHT.get(t["relation"], 0.5)}
        self.edges[key] = edge
        self.triples.append(edge)
        self.graph.add_edge(t["head"], t["tail"], key=eid, **edge)

    def edge_text(self, e):
        n = self.graph.nodes
        return f"{n[e['head']]['name']} -[{e['relation']}]-> {n[e['tail']]['name']}"

    # ---- Step 4-5
    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(EMBED_MODEL)
        return self._embedder

    def embed(self, texts, query=False):
        if query and len(texts) == 1:                      # LRU cache of frequent query embeddings
            hit = self._qcache.get(texts[0])
            if hit is not None:
                return hit[None, :]
        raw = texts
        if query:
            texts = ["Represent this sentence for searching relevant passages: " + t for t in texts]
        with self._lock:
            v = self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        v = np.asarray(v, dtype="float32")
        if query and len(raw) == 1:
            if len(self._qcache) > 2000:
                self._qcache.clear()
            self._qcache[raw[0]] = v[0]
        return v

    def _embed_and_index(self):
        items = []   # multi-granularity: entity / community / chunk
        for eid, d in self.graph.nodes(data=True):
            items.append({"kind": "entity", "id": eid, "text": f"{d['name']} ({d['type']}): {d['desc']}", "entities": [eid]})
        und = nx.Graph(self.graph.to_undirected())
        self.communities = [sorted(c) for c in nx.algorithms.community.greedy_modularity_communities(und) if len(c) > 1]
        for i, comm in enumerate(self.communities):
            rels = sorted({e["relation"] for e in self.triples if e["head"] in comm and e["tail"] in comm})
            names = ", ".join(self.graph.nodes[n]["name"] for n in comm)
            items.append({"kind": "community", "id": f"COMM-{i}", "text": f"Community summary: {names}. Relations: {', '.join(rels)}.", "entities": comm})
        for c in self.chunks:
            items.append({"kind": "chunk", "id": c["chunk_id"], "text": c["text"], "entities": RESOLVER.resolve(c["text"])})
        self.items = items
        sig = hashlib.md5("".join(i["text"] for i in items).encode()).hexdigest()
        cache = DATA_DIR / f"emb_{sig}.npy"
        if cache.exists():
            mat = np.load(cache)
        else:
            mat = self.embed([i["text"] for i in items])
            np.save(cache, mat)
        self.dim = mat.shape[1]
        self.hnsw = faiss.IndexHNSWFlat(self.dim, 32, faiss.METRIC_INNER_PRODUCT)
        self.hnsw.hnsw.efConstruction = 80
        self.hnsw.add(mat)
        self.hnsw.hnsw.efSearch = 64
        self.stats.update(vectors=len(items), communities=len(self.communities), embed_dim=self.dim)
        cent = nx.degree_centrality(und)
        self.centrality_rank = {n: r for r, (n, _) in enumerate(sorted(cent.items(), key=lambda kv: -kv[1]))}

    # ---- Step 6: persistence (local stand-in for Azure Blob snapshot + Cosmos partitioned adjacency lists)
    def persist(self):
        snap = {"tenant": TENANT_ID, "partition_key": "/hospital_tenant_id", "stats": self.stats,
                "adjacency": [{"id": e["edge_id"], "hospital_tenant_id": TENANT_ID, **{k: e[k] for k in ("head", "relation", "tail", "provenance", "weight")}} for e in self.triples]}
        (DATA_DIR / "graph_snapshot.json").write_text(json.dumps(snap, indent=1))

    # ---- retrieval
    def dense_entity_ranking(self, query, n=24):
        qv = self.embed([query], query=True)
        scores, idx = self.hnsw.search(qv, n)
        best = {}
        for s, i in zip(scores[0], idx[0]):
            for e in self.items[i]["entities"]:
                w = float(s) * (0.6 if self.items[i]["kind"] != "entity" else 1.0)
                if w > best.get(e, -1):
                    best[e] = w
        return [e for e, _ in sorted(best.items(), key=lambda kv: -kv[1])], qv[0]

    def hybrid_seeds(self, query, rrf_k=None, n_seeds=3):
        rrf_k = rrf_k or HP.rrf_k
        dense, qv = self.dense_entity_ranking(query)
        lexical = RESOLVER.resolve(query)
        fused = defaultdict(float)
        for r, e in enumerate(dense):
            fused[e] += 1 / (rrf_k + r + 1)
        for e in dense:
            fused[e] += 1 / (rrf_k + self.centrality_rank[e] + 1) * 0.5   # graph centrality signal
        for r, e in enumerate(lexical):
            fused[e] += 2 / (rrf_k + r + 1)                                # exact alias entry-point
        ranked = [e for e, _ in sorted(fused.items(), key=lambda kv: -kv[1])]
        seeds = lexical[:4] if lexical else ranked[:n_seeds]
        if 0 < len(seeds) < 2:
            seeds += [e for e in ranked if e not in seeds][:1]
        return seeds, qv

    def traverse(self, seeds, max_hops=None, top_k=None):
        """1-3 hop BFS over the property graph then per-seed top-K pruning. Returns (pruned_edges, unpruned_edges)."""
        max_hops = max_hops or HP.max_hops
        top_k = top_k or HP.top_k_edges
        und = self.graph.to_undirected(as_view=True)
        pruned, raw = {}, {}
        for s in seeds:
            if s not in self.graph:
                continue
            dist = nx.single_source_shortest_path_length(und, s, cutoff=max_hops)
            cand = {}
            for (h, r, t), e in self.edges.items():
                if h in dist and t in dist:
                    d = max(min(dist[h], dist[t]), 0) + 1
                    if d <= max_hops:
                        cand[e["edge_id"]] = (e["weight"] / d, e)
            for eid, (_, e) in cand.items():
                raw[eid] = e
            for eid, (_, e) in sorted(cand.items(), key=lambda kv: -kv[1][0])[:top_k]:
                pruned[eid] = e
        return list(pruned.values()), list(raw.values())

    def naive_baseline_tokens(self, query, seeds):
        """Tokens a flat pipeline would inject: top-5 parent chunks in full + unpruned 3-hop triples."""
        key = (query, tuple(seeds))
        if key in self._naive:
            return self._naive[key]
        _, raw3 = self.traverse(seeds, max_hops=3, top_k=10**6)
        qv = self.embed([query], query=True)
        scores, idx = self.hnsw.search(qv, 40)
        chunk_ids = [self.items[i]["id"] for i in idx[0] if self.items[i]["kind"] == "chunk"][:5]
        toks = sum(self.chunk_by_id[c]["tokens"] for c in chunk_ids)
        toks += sum(count_tokens(self.edge_text(e)) + 6 for e in raw3)
        self._naive[key] = toks
        return toks


_KB = None
_KB_LOCK = threading.Lock()


def get_kb() -> KnowledgeBase:
    global _KB
    with _KB_LOCK:
        if _KB is None:
            _KB = KnowledgeBase()
        return _KB

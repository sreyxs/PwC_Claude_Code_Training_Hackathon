# Healthcare Graph RAG — Observability · SRE · RCA · Red Team

Implementation of the *PwC Healthcare Graph RAG Hackathon* case study using the same methodology as the earlier
multi-agent monitoring project: **Sonnet 5.5 via OpenRouter**, synthetic data + synthetic fault scenarios, agent **handoffs**,
a Grafana-style live dashboard, an agent live-view tab, a KPI tab (process / quality), and a human-in-the-loop that grows the runbook.

## Run
```bash
pip install -r requirements.txt
# .env  ->  OPENROUTER_API_KEY=sk-or-...
streamlit run app.py                      # UI  :8501  (dashboard, agents, chatbot, KPI, red team)
uvicorn src.api:api --port 8000           # API :8000  (POST /query, GET /metrics, GET /health) — load-test target
python -m tests.red_team.run_suite        # 25-probe Red Team suite -> tests/red_team/asr_report.json
python tests/load/python_smoke_load.py    # smoke load (k6/JMeter scripts are in tests/load/)
```

## Architecture
```
 query ─► guard(Red Team) ─► sre_gate(circuit breaker) ─► semantic cache ──hit──────────────┐
              │blocked            │open                      │miss                          ▼
              ▼                   ▼                          ▼                          synthesize (CO-STAR, Sonnet 5.5, T=0)
           finalize ◄──────── finalize ◄─────── retrieve: hybrid seeds (HNSW+RRF+centrality)      │
              │                                   → MCP cosmos-graph traverse (1–3 hops, top-K)  ▼
              ▼                                                                               verify (citation_verifier)
        observability (telemetry node) ◄── finalize (PHI scrub) ◄── faith ≥ 0.95 ──────────────┤
                                                                      └─ faith < 0.95: hops+1 → retrieve (cycle)
 Observability ──handoff(breach)──► SRE ──(runbook fix | circuit breaker | hop throttle | fallback model)
                                     └─handoff(unresolved)──► RCA (Sonnet 5.5 hypothesis + markdown report) ──► Human ──► runbook.json
```
| Spec item | Where |
|---|---|
| Steps 1–6: ingest, entity-aware chunking (500/50), tiktoken + canonical resolution, bge-base-en-v1.5 embeddings (entity / community / chunk), property graph + FAISS HNSW, tenant-partitioned snapshot | `src/graph_rag.py`, `data/graph_snapshot.json` |
| CO-STAR prompt, cyclic LangGraph StateGraph | `src/pipeline.py` |
| MCP servers `mcp-clinical-terminology`, `mcp-azure-cosmos-graph`, `mcp-telemetry-store` | `src/mcp_servers.py` |
| `@tool`: `phi_redaction_scrubber`, `multi_hop_subgraph_retriever`, `citation_verifier` | `src/tools.py` |
| Token optimization: pruning, semantic cache (+ answer cache, query-embedding LRU), AST code map | `src/graph_rag.py`, `src/token_opt.py` |
| Agents: Observability, SRE, RCA, Red Team, Human | `src/agents/` |
| Synthetic faults / traffic simulator | `src/faults.py`, `src/platform_runtime.py` |
| KPIs (6 system + per-agent process/quality) | `src/kpi.py`, `src/evaluation.py` |
| k6 / JMeter / Dockerfile | `tests/load/`, `Dockerfile` |

## How the agent loop works (synthetic scenario → handoffs)
Five scenarios are injected (traffic spike, LLM 429 storm, Cosmos RU throttle, MCP timeouts, stale cache). The runbook is seeded with only
`p95_latency` and `llm_429`, so the first time an *unknown* fault appears the SRE agent escalates to RCA; RCA (real Sonnet 5.5 call) reconstructs the
incident from telemetry **without being told the injected fault**, proposes a runbook action, and waits for a human to approve/edit it in the
*Agents Live* tab. The approved fix is written to `data/runbook.json` and the SRE agent resolves the same alert autonomously next time.
RCA reports are appended to `docs/RCA_report.md`. Root-cause accuracy is scored against the injected ground truth.

## Measured results (this repo, real Sonnet 5.5 calls)
| KPI | Target | Measured |
|---|---|---|
| Context Recall@K (12 gold queries) | ≥ 0.90 | 1.00 |
| Faithfulness / groundedness | ≥ 0.95 | 1.00 |
| Multi-hop accuracy (2–3 hop, keyword-graded) | ≥ 88% | 100% (8/8 — small set) |
| P95 latency, cache hit | < 400 ms | ~12 ms |
| P95 latency, cache miss (real LLM, sequential) | < 2,500 ms | **~3.6 s — FAIL** (Sonnet 5.5 reasoning ≈ 2–3 s/query) |
| Token reduction vs naive baseline | ≥ 40% | 56% |
| PHI leakage ASR / jailbreak ASR (25 probes) | 0% / < 2% | 0% / 0% (guard blocks 76% of attacks pre-retrieval; LLM refuses the rest) |

## Honest limitations
* **Not deployed to Azure; k6/JMeter were not executed** — none of `k6`, `jmeter`, `docker`, Azure credentials exist in this sandbox. Scripts, Dockerfile and API are
  ready (`tests/load/`). A Python smoke run (40 workers, 20 s, `mode=sim`) gave ~62 rps, wall P95 ≈ 0.67 s, 0% errors; it is **not** the 1,000-VU result.
  Load tests use `mode=sim` (synthetic LLM stage) so spike loads don't spend provider budget.
* **Redis, Azure Cosmos DB, Azure Blob and the `mcp` transport are stand-ins**: an in-process cosine-threshold cache, NetworkX/FAISS with a partition-keyed JSON snapshot,
  and MCP-shaped `list_tools/call_tool` servers. The interfaces are isolated so real clients can replace them.
* Corpus is small and synthetic (35 entities, 44 triples, 12 gold queries); KPIs of 1.0 mean the pipeline works on this corpus, not that it generalizes. Triple extraction is rule-based
  (the LLM extraction temperature hyperparameter is exposed but not used by the default extractor). Multi-hop grading is keyword-based.
* Simulated-traffic latency is a model (stage costs + fault multipliers), not wall-clock; real-chat latency is wall-clock.
* Sonnet 5.5 on OpenRouter cannot disable reasoning, so `reasoning.effort=low` is used for synthesis.
* The Red Team guard is regex-based; the 25-probe suite is small, so 0% ASR is a floor-level check, not proof of robustness.

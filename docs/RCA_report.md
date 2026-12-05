# Root Cause Analysis — INC-002 (mcp_timeout)

- **Generated:** 2026-12-05 09:07:34  |  **Analysis time:** 8.8s  |  **Model:** anthropic/claude-sonnet-5.5
- **Detected by:** Observability agent → **Escalated by:** SRE agent (Unresolved: no runbook entry and no safe automated debug path. Requesting root-cause reconstruction.)
- **Root-cause category:** `mcp_tool_timeout` — MCP tool/server timeouts (terminology or graph connector)  (confidence 80%)

## Summary
The mcp-azure-cosmos-graph tool timed out at its 3000ms limit on 2 of 18 requests (11.1%), while 429 and Cosmos throttle rates were 0. The failures are isolated to the MCP retrieval hop, with no retry configured, so transient tool slowness surfaced directly as user-facing errors.

## Reconstructed timeline
1. Window of 18 requests: 16 ok, 2 mcp_timeout (error_rate 0.111, rate_mcp 0.111), tripping the >10% alert.
1. Q00016 failed at 3077ms with 'mcp-azure-cosmos-graph timed out after 3000ms' (cache miss).
1. Q00018 failed at 3096.8ms with the same 3000ms timeout signature (cache miss).
1. rate_429=0.0 and rate_cosmos=0.0 rule out LLM rate limits and Cosmos RU throttling.
1. System state shows mcp_retry=false, breaker closed, max_hops=1, so no mitigation was active and p95 rose to 4053ms.

## Evidence
- Status counts: `{'ok': 16, 'mcp_timeout': 2}`
- Error signatures: `{'mcp_timeout': 2}`
- P95 latency before/after: `[4053.0, None]` ms
- Stage latency before vs after: `{'before': {'cache': 542.1, 'retrieve': 373.0, 'llm': 672.3}, 'after': {}}`
- Faithfulness (cache hit vs miss): `[1.0, 1.0]`

## Contributing factors
- MCP retry/backoff is disabled (mcp_retry=false), so a single slow call fails the request
- Both failures were cache misses that had to go through the MCP retrieval path (cache_hit only 22%)
- Hard 3000ms tool timeout with no fallback
- Small sample (n=18) makes the rate sensitive to just 2 failures
- Circuit breaker closed, so repeated calls continue to hit the slow tool

## Hypotheses
- **Transient MCP tool slowness/timeouts with no retry configured** (likelihood 0.7): for — Both failures hit exactly the 3000ms timeout; mcp_retry=false; other 16 requests succeeded with a normal p50 of ~1093ms; against — Only 2 failures, so the sample is small and the underlying MCP cause is not directly observed
- **Cosmos graph backend degradation causing slow queries** (likelihood 0.15): for — The tool wraps the Cosmos graph and timed out during retrieval; against — rate_cosmos=0.0 and no throttle signatures; the before-retrieve stage latency was normal at ~373ms
- **Load spike saturating the MCP server** (likelihood 0.1): for — p95 rose to ~4053ms; against — Request count is low (n=18), the p50 is healthy, and there is no sign of broad saturation

## Remediation steps
1. Enable retry with exponential backoff and jitter for mcp-azure-cosmos-graph calls
2. Check MCP server health, connection pool and cold-start latency for the Cosmos graph tool around the failed qids
3. Review the 3000ms timeout against the retrieve-stage baseline (~373ms) and tune it if the tail is legitimately longer
4. Keep the circuit breaker ready to open if the timeout rate persists after retries
5. Improve cache warming for frequent queries to reduce MCP dependence

## Proposed runbook entry (pending human approval)
- alert: `mcp_timeout` → action: `retry_backoff_mcp` — When mcp_timeout exceeds 10% with zero 429 and zero Cosmos throttling, enable MCP retry with exponential backoff before considering the circuit breaker or RU scaling.

---

# Root Cause Analysis — INC-001 (p95_latency)

- **Generated:** 2026-12-05 09:07:38  |  **Analysis time:** 10.7s  |  **Model:** anthropic/claude-sonnet-5.5
- **Detected by:** Observability agent → **Escalated by:** SRE agent (Unresolved: runbook action reduce_hops did not clear the breach. Requesting root-cause reconstruction.)
- **Root-cause category:** `mcp_tool_timeout` — MCP tool/server timeouts (terminology or graph connector)  (confidence 82%)

## Summary
Five of 30 requests failed with mcp_timeout against mcp-azure-cosmos-graph at the 3000 ms limit, which accounts for the P95 of ~5042 ms. No 429 or Cosmos throttle signals were present, so the slowdown is in the MCP retrieval tool path and not in the LLM or RU capacity.

## Reconstructed timeline
1. Before the action, cache stage latency was 772.7 ms while retrieve was 44.6 ms and llm 655.6 ms, with P95 at 5042 ms and n=12.
1. Five requests (Q00016, Q00018, Q00019, Q00022, Q00026) hit mcp_timeout at 3077-3140 ms, matching the 3000 ms tool timeout.
1. The SRE applied reduce_hops (max_hops=1), but the timeouts continued because they come from the MCP call itself.
1. After the action, retrieve latency rose to 856.5 ms (from 44.6 ms) while cache dropped to 87.9 ms, and P95 only fell to 3116 ms, still above the 2500 ms threshold.
1. rate_429=0, rate_cosmos=0 and error_rate=0 at open, which excludes LLM rate limiting and Cosmos RU throttling; mcp_retry remains false.

## Evidence
- Status counts: `{'ok': 24, 'mcp_timeout': 5, 'blocked': 1}`
- Error signatures: `{'mcp_timeout': 5}`
- P95 latency before/after: `[5042.0, 3116.0]` ms
- Stage latency before vs after: `{'before': {'cache': 772.7, 'retrieve': 44.6, 'llm': 655.6}, 'after': {'cache': 87.9, 'retrieve': 856.5, 'llm': 474.5}}`
- Faithfulness (cache hit vs miss): `[1.0, 1.0]`

## Contributing factors
- No MCP retry or backoff is configured (mcp_retry=false), so one slow call becomes a hard failure at 3000 ms.
- The circuit breaker is closed, so requests keep waiting for the full timeout on a degraded tool.
- Retrieve-stage latency rose roughly 19x after the change, indicating a slow or unstable MCP/Cosmos graph backend.
- The low cache hit ratio (0.23 window, 0.333 at open) sends more requests to the slow retrieval path.
- The one blocked request (prompt_injection) is a benign guard action and is unrelated.

## Hypotheses
- **MCP tool (mcp-azure-cosmos-graph) timeouts cause the tail latency** (likelihood 0.82): for — 5 mcp_timeout errors at about 3.1 s, all with the 'timed out after 3000ms' message; retrieve latency jumped to 856 ms; the P95 of 5042 ms is consistent with timeouts.; against — Rates of Cosmos throttling and 429 are 0, so the underlying cause of the MCP slowness is not identified.
- **Cosmos RU throttling slows graph queries** (likelihood 0.1): for — Retrieve latency increased sharply after the action and the backend is Cosmos graph.; against — rate_cosmos=0.0 and no throttling errors; failures are tool timeouts, not 429s from Cosmos.
- **Low cache hit ratio and load increase retrieval pressure** (likelihood 0.08): for — Cache hit ratio is only 0.23-0.333, so most requests go to the retrieval path.; against — No evidence of a load spike; the sample is small (n=12), and failures are tied to specific timeouts, not volume.

## Remediation steps
1. Enable retry with exponential backoff and jitter on mcp-azure-cosmos-graph calls (retry_backoff_mcp).
2. Check the MCP server and Cosmos graph query latency and logs for slow traversals or cold connections.
3. Open the circuit breaker if timeouts persist, and serve cached or degraded answers to avoid 3 s stalls.
4. Tune the MCP timeout and hop depth once the backend is healthy, and warm the cache for frequent queries.
5. Confirm that P95 is back under 2500 ms and mcp_timeout rate is 0 over the next window.

## Proposed runbook entry (pending human approval)
- alert: `p95_latency` → action: `retry_backoff_mcp` — When P95 breaches with mcp_timeout errors at the 3000 ms limit and no 429 or Cosmos throttling, and reduce_hops does not help, enable MCP retry with backoff and consider opening the circuit breaker.

---


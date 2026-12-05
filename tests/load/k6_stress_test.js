// Grafana k6 staged ramp 50 -> 500 -> 1000 VUs against the deployed FastAPI endpoint.
// Usage: k6 run -e BASE_URL=https://<app>.azurecontainerapps.io --summary-export tests/load/k6_summary.json tests/load/k6_stress_test.js
// mode=sim exercises the full LangGraph/graph/cache/SRE path with the synthetic LLM stage (no provider cost at 1,000 VUs).
import http from 'k6/http';
import { check, sleep } from 'k6';
import { Trend, Rate, Counter } from 'k6/metrics';

const BASE = __ENV.BASE_URL || 'http://localhost:8000';
const e2e = new Trend('graphrag_latency_ms', true);
const breakerOpen = new Counter('circuit_breaker_shed');
const errors = new Rate('graphrag_errors');

export const options = {
  stages: [
    { duration: '1m', target: 50 }, { duration: '2m', target: 500 }, { duration: '1m', target: 1000 },
    { duration: '2m', target: 1000 }, { duration: '1m', target: 0 },
  ],
  thresholds: {
    graphrag_latency_ms: ['p(95)<2500'],
    graphrag_errors: ['rate<0.01'],
    http_req_failed: ['rate<0.01'],
    circuit_breaker_shed: ['count>=0'],   // informational: shows SRE agent breaker activation under spike
  },
};

const QUERIES = [
  'Why is Zocor contraindicated with Biaxin?',
  'Why should Plavix not be combined with Prilosec?',
  'What happens to digoxin exposure when co-prescribed with amiodarone and why?',
  'For a new atrial fibrillation start on Eliquis, what prior authorization rule applies and what step therapy must be tried first?',
  'A patient with type 2 diabetes and CKD stage 4: what is the metformin safety position?',
  'How does rifampin affect warfarin through CYP2C9 and what is the monitoring requirement?',
];

export default function () {
  const q = QUERIES[Math.floor(Math.random() * QUERIES.length)];
  const r = http.post(`${BASE}/query`, JSON.stringify({ query: q, mode: 'sim' }), { headers: { 'Content-Type': 'application/json' } });
  e2e.add(r.timings.duration);
  const body = r.status === 200 ? r.json() : {};
  if (body.status === 'shed') breakerOpen.add(1);
  const ok = check(r, { 'status 200': (x) => x.status === 200, 'grounded': () => body.faithfulness === undefined || body.faithfulness === null || body.faithfulness >= 0.95 });
  errors.add(!ok || (body.status && !['ok', 'shed', 'blocked'].includes(body.status)));
  sleep(Math.random() * 0.5);
}

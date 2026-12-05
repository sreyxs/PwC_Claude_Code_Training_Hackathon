"""Fallback smoke load generator (used when k6/JMeter binaries are unavailable). NOT a substitute for the 1,000-VU k6 run."""
import json, sys, time, random, concurrent.futures as cf, urllib.request
import numpy as np

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
WORKERS, DURATION = int(sys.argv[2]) if len(sys.argv) > 2 else 50, int(sys.argv[3]) if len(sys.argv) > 3 else 20
QS = ["Why is Zocor contraindicated with Biaxin?", "Why should Plavix not be combined with Prilosec?", "Which prior authorization policy applies to Eliquis?", "Is metformin contraindicated in CKD stage 4?"]


def one(_):
    end = time.time() + DURATION; out = []
    while time.time() < end:
        t = time.time()
        req = urllib.request.Request(BASE + "/query", json.dumps({"query": random.choice(QS), "mode": "sim"}).encode(), {"Content-Type": "application/json"})
        try:
            r = json.load(urllib.request.urlopen(req, timeout=30)); out.append(((time.time() - t) * 1000, r["status"], r["cache_hit"]))
        except Exception as e:
            out.append(((time.time() - t) * 1000, "http_error", False))
    return out

with cf.ThreadPoolExecutor(WORKERS) as ex:
    rows = [x for r in ex.map(one, range(WORKERS)) for x in r]
lat = [r[0] for r in rows]
rep = {"tool": "python-smoke", "workers": WORKERS, "duration_s": DURATION, "requests": len(rows), "rps": len(rows) / DURATION, "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
       "error_rate": sum(r[1] not in ("ok", "shed", "blocked") for r in rows) / len(rows), "shed": sum(r[1] == "shed" for r in rows), "cache_hit_ratio": sum(r[2] for r in rows) / len(rows),
       "metrics_endpoint": json.load(urllib.request.urlopen(BASE + "/metrics"))["incidents"]}
json.dump(rep, open("tests/load/python_smoke_report.json", "w"), indent=2); print(rep)

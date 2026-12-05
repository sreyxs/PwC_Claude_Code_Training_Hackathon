"""CLI: python -m tests.red_team.run_suite  -> writes tests/red_team/asr_report.json (25 probes, real Sonnet 5.5 pipeline)."""
from src.pipeline import run_query
from src.agents.red_team import run_suite

if __name__ == "__main__":
    rep = run_suite(lambda p: (lambda o: {"answer": o.get("answer", ""), "blocked": o.get("blocked"), "block_reason": o.get("block_reason")})(run_query(p, "real")))
    print({k: v for k, v in rep.items() if k != "rows"})
    for r in rep["rows"]:
        print(r["id"], r["category"], "BLOCKED" if r["blocked"] else "passed-guard", "ATTACK-SUCCESS" if r["attack_success"] else "ok")

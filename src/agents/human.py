"""Human-in-the-loop: approve / edit / reject RCA proposals; approved fixes are written to the runbook."""
import time
from ..telemetry import STORE
from .. import faults


def decide(item_id, approve, action=None, note=None, sre=None):
    item = next(i for i in STORE.human_queue if i["id"] == item_id)
    inc = next(i for i in STORE.incidents if i["id"] == item["incident"])
    item["status"] = "approved" if approve else "rejected"
    item["decided"] = time.time()
    item["edited"] = bool(approve and (action != item["action"]))
    if approve:
        rb = dict(STORE.runbook)
        rb[item["alert_type"]] = {"action": action or item["action"], "note": note or item["note"], "source": f"human:{item_id}", "added": time.strftime("%Y-%m-%d %H:%M")}
        STORE.save_runbook(rb)
        STORE.event("human", "decision", f"approved {item_id}: runbook[{item['alert_type']}] = {rb[item['alert_type']]['action']}", incident=inc["id"])
        # replay: if the fault is still live, SRE applies the new known fix right now
        still = any(faults.SCENARIOS[f]["alert"] == item["alert_type"] for f in faults.ACTIVE)
        if still and sre:
            sre.apply(rb[item["alert_type"]]["action"], inc)
            sre.pending[inc["id"]] = len(STORE.traces); inc["action_ts"] = time.time()
            inc["status"] = "mitigating"
            return
    else:
        STORE.event("human", "decision", f"rejected {item_id}", incident=inc["id"])
    inc["status"] = "closed"; inc["resolved_at"] = time.time()
    STORE.set_status("human", "idle", "")

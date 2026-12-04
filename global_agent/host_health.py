"""Read-only health check of the isolated scheduled GTA jobs on the VM.

No ledger, credentials, network, raw journals, restarts or trades. Run on host.
Exit codes: 0 healthy, 1 degraded, 2 failed/unknown.
"""
import json
import subprocess
from datetime import datetime, timezone

JOBS = (
    "global-mark", "rebalance-preview", "equity-research", "etf-reference",
    "commodity-reference", "ike-research", "crypto-shadow", "corporate-audit",
    "dividend-register", "dividend-publish",
)
PROPS = ("LoadState", "ActiveState", "SubState", "Result",
         "ExecMainStartTimestamp", "ExecMainStatus",
         "LastTriggerUSec", "NextElapseUSecRealtime")
EMPTY = ("", "n/a", "0")

def show(unit):
    result = subprocess.run(
        ["systemctl", "show", "--no-pager", "--property=" + ",".join(PROPS), unit],
        capture_output=True, text=True, timeout=4, check=False,
    )
    if result.returncode:
        raise RuntimeError("systemctl query failed")
    return dict(line.split("=", 1) for line in result.stdout.splitlines()
                if "=" in line and line.split("=", 1)[0] in PROPS)

def assess(timer, service):
    if any(x.get("LoadState") != "loaded" for x in (timer, service)):
        return "missing"
    if service.get("ActiveState") == "failed" or service.get("Result", "") not in ("", "success"):
        return "failed"
    if timer.get("ActiveState") != "active":
        return "timer_inactive"
    if timer.get("NextElapseUSecRealtime", "") in EMPTY:
        return "no_next_run"
    if service.get("ActiveState") in ("activating", "active", "deactivating"):
        return "running"
    if service.get("ActiveState") != "inactive":
        return "unknown"
    if service.get("ExecMainStartTimestamp", "") in EMPTY:
        return "not_run"
    if service.get("Result") != "success" or service.get("ExecMainStatus") != "0":
        return "unknown"
    return "ok"

def collect(query=show, now=None):
    rows = []
    for job in JOBS:
        prefix = "gta-" + job
        try:
            timer = query(prefix + ".timer")
            service = query(prefix + ".service")
            state = assess(timer, service)
            row = {"job": job, "state": state,
                   "last_trigger": timer.get("LastTriggerUSec") or None,
                   "next_run": timer.get("NextElapseUSecRealtime") or None}
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError):
            row = {"job": job, "state": "unknown"}
        rows.append(row)
    states = {row["state"] for row in rows}
    level = ("failed" if states & {"failed", "missing", "unknown"}
             else "degraded" if states & {"timer_inactive", "no_next_run", "not_run"}
             else "ok")
    return {"schema": 1, "checked_utc": (now or datetime.now(timezone.utc)).isoformat(),
            "state": level, "research_only": True, "real_trading": False,
            "jobs": rows,
            "note": "Systemd execution health only; not market data freshness or valuation validity."}

def main():
    report = collect()
    print(json.dumps(report, indent=2, allow_nan=False))
    return {"ok": 0, "degraded": 1, "failed": 2}[report["state"]]

if __name__ == "__main__":
    raise SystemExit(main())

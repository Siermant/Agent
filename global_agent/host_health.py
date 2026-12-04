"""Read-only host health checks; no ledger, credentials, network or trades."""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime, timezone

JOBS = (
    "global-mark", "rebalance-preview", "equity-research", "etf-reference",
    "commodity-reference", "ike-research", "crypto-shadow", "corporate-audit",
    "dividend-register", "dividend-publish",
)
DEPENDENT = ("global-input", "audit-input", "rebalance-publish",
             "crypto-shadow-publish", "etf-publish", "commodity-publish")
PROPS = ("LoadState", "ActiveState", "SubState", "Result",
         "ExecMainStartTimestamp", "ExecMainStatus",
         "LastTriggerUSec", "NextElapseUSecRealtime")
EMPTY = ("", "n/a", "0", None)

def show(unit):
    result = subprocess.run(
        ["systemctl", "show", "--no-pager", "--property=" + ",".join(PROPS), unit],
        capture_output=True, text=True, timeout=4, check=False,
        env={**os.environ, "LC_ALL": "C"},
    )
    if result.returncode:
        raise RuntimeError("systemctl query failed")
    return dict(line.split("=", 1) for line in result.stdout.splitlines()
                if "=" in line and line.split("=", 1)[0] in PROPS)

def assess_service(service):
    if service.get("LoadState") != "loaded":
        return "missing"
    if service.get("ActiveState") == "failed" or service.get("Result", "") not in ("", "success"):
        return "failed"
    if service.get("ActiveState") in ("activating", "active", "deactivating"):
        return "running"
    if service.get("ActiveState") != "inactive":
        return "unknown"
    if service.get("ExecMainStartTimestamp") in EMPTY:
        return "not_run"
    if service.get("Result") != "success" or service.get("ExecMainStatus") != "0":
        return "unknown"
    return "ok"

def assess(timer, service):
    state = assess_service(service)
    if timer.get("LoadState") != "loaded" or state == "missing":
        return "missing"
    if state in ("failed", "unknown"):
        return state
    if timer.get("ActiveState") != "active":
        return "timer_inactive"
    if state == "running":
        return state
    if timer.get("NextElapseUSecRealtime") in EMPTY:
        return "no_next_run"
    return state

def stamp(value):
    return None if value in EMPTY else value

def collect(query=show, now=None):
    rows = []
    for job in JOBS + DEPENDENT:
        prefix = "gta-" + job
        scheduled = job in JOBS
        try:
            service = query(prefix + ".service")
            timer = query(prefix + ".timer") if scheduled else {}
            state = assess(timer, service) if scheduled else assess_service(service)
            row = {"job": job, "state": state,
                   "kind": "scheduled" if scheduled else "dependent",
                   "last_execution": stamp(service.get("ExecMainStartTimestamp")),
                   "last_trigger": stamp(timer.get("LastTriggerUSec")),
                   "next_run": stamp(timer.get("NextElapseUSecRealtime"))}
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError):
            row = {"job": job, "state": "unknown",
                   "kind": "scheduled" if scheduled else "dependent"}
        rows.append(row)
    states = {row["state"] for row in rows}
    level = ("failed" if states & {"failed", "missing", "unknown"}
             else "degraded" if states & {"timer_inactive", "no_next_run", "not_run"}
             else "ok")
    return {"schema": 2, "checked_utc": (now or datetime.now(timezone.utc)).isoformat(),
            "state": level, "research_only": True, "real_trading": False,
            "jobs": rows,
            "note": "Systemd execution health only; not market data freshness or valuation validity."}

def save(report, path, group_readable=False):
    path = Path(path)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
            name = Path(f.name)
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            if group_readable:
                os.fchmod(f.fileno(), 0o640)
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if name is not None:
            name.unlink(missing_ok=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--group-readable", action="store_true")
    args = parser.parse_args()
    report = collect()
    if args.output is not None:
        save(report, args.output, args.group_readable)
        print(json.dumps({"state": report["state"], "checked_utc": report["checked_utc"],
                          "issues": [{"job": r["job"], "state": r["state"]} for r in report["jobs"]
                                     if r["state"] not in ("ok", "running")]}))
        # Service succeeded at collecting a report, even when jobs are unhealthy.
        return 0
    print(json.dumps(report, indent=2, allow_nan=False))
    return {"ok": 0, "degraded": 1, "failed": 2}[report["state"]]

if __name__ == "__main__":
    raise SystemExit(main())

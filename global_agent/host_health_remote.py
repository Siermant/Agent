"""Publish only the bounded host-health allowlist to the private diagnostics repo."""
import json
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.error import HTTPError
from .host_health import JOBS, DEPENDENT
from .remote_diag import GitHubSink
from . import remote_diag

SOURCE = Path("/var/lib/gta-host-health-v3/health.json")
LIMIT = 32768
STATES = {"ok", "running", "not_run", "missing", "unknown", "failed",
          "timer_inactive", "no_next_run"}

def summarize(path, now):
    with Path(path).open("rb") as f:
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Oversized health report")
    r = json.loads(raw)
    if (r.get("schema") != 2 or r.get("research_only") is not True
            or r.get("real_trading") is not False):
        raise ValueError("Unexpected report schema or flags")
    checked = datetime.fromisoformat(r["checked_utc"])
    if checked.tzinfo is None or not timedelta(0) <= now - checked <= timedelta(minutes=12):
        raise ValueError("Stale or future health report")
    expected = {j: "scheduled" for j in JOBS}
    expected.update({j: "dependent" for j in DEPENDENT})
    rows = r["jobs"]
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("Unexpected number of jobs")
    clean = {}
    for row in rows:
        job = row["job"]
        if job not in expected or job in clean or row["kind"] != expected[job] or row["state"] not in STATES:
            raise ValueError("Unexpected job or state")
        clean[job] = {"job": job, "kind": expected[job], "state": row["state"]}
    states = {row["state"] for row in clean.values()}
    level = ("failed" if states & {"failed", "missing", "unknown"}
             else "degraded" if states & {"timer_inactive", "no_next_run", "not_run"}
             else "ok")
    if level != r.get("state"):
        raise ValueError("Inconsistent health summary")
    return {"schema": 1, "checked_utc": checked.astimezone(timezone.utc).isoformat(),
            "published_utc": now.astimezone(timezone.utc).isoformat(),
            "state": level, "research_only": True, "real_trading": False,
            "jobs": [clean[j] for j in expected],
            "scope": "systemd_execution_health_only"}

def publish(path, token_path, now=None, sink_factory=GitHubSink, sleep=time.sleep):
    report = summarize(path, now or datetime.now(timezone.utc))
    token = Path(token_path).read_text().strip()
    sink = sink_factory(token)
    remote_diag.FILES["host_health"] = "host-health.json"
    try:
        try:
            sink.send("host_health", report)
        except HTTPError as exc:
            if exc.code != 409:
                raise
            sleep(2)
            sink.send("host_health", report)
    finally:
        remote_diag.FILES.pop("host_health", None)
    return report

def main():
    try:
        report = publish(SOURCE, Path(os.environ["CREDENTIALS_DIRECTORY"]) / "github-token")
        print(json.dumps({"state": "published", "health": report["state"],
                          "checked_utc": report["checked_utc"], "jobs": len(report["jobs"])}))
    except Exception as exc:
        error = {"state": "publish_failed", "error_type": type(exc).__name__}
        if isinstance(exc, HTTPError):
            error["http_code"] = exc.code
        print(json.dumps(error))
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

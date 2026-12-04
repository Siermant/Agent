import subprocess
import unittest
from global_agent.host_health import JOBS, assess, collect

def timer(**changes):
    return dict(LoadState="loaded", ActiveState="active",
                NextElapseUSecRealtime="tomorrow", **changes) if not changes else {
                "LoadState":"loaded", "ActiveState":"active",
                "NextElapseUSecRealtime":"tomorrow", **changes}

def service(**changes):
    return {"LoadState":"loaded", "ActiveState":"inactive", "Result":"success",
            "ExecMainStartTimestamp":"today", "ExecMainStatus":"0", **changes}

class HostHealthTests(unittest.TestCase):
    def test_oneshot_success(self):
        self.assertEqual(assess(timer(), service()), "ok")
    def test_failed_even_when_timer_active(self):
        self.assertEqual(assess(timer(), service(Result="exit-code")), "failed")
    def test_missing_and_inactive(self):
        self.assertEqual(assess(timer(LoadState="not-found"), service()), "missing")
        self.assertEqual(assess(timer(ActiveState="inactive"), service()), "timer_inactive")
    def test_pending_and_running(self):
        self.assertEqual(assess(timer(), service(ExecMainStartTimestamp="")), "not_run")
        self.assertEqual(assess(timer(), service(ActiveState="activating")), "running")
        self.assertEqual(assess(timer(NextElapseUSecRealtime="n/a"), service()), "no_next_run")
    def test_collect(self):
        report = collect(lambda unit: timer() if unit.endswith(".timer") else service())
        self.assertEqual(report["state"], "ok")
        self.assertEqual(len(report["jobs"]), len(JOBS))
        self.assertFalse(report["real_trading"])
    def test_timeout(self):
        def query(unit):
            if unit == "gta-global-mark.service":
                raise subprocess.TimeoutExpired("systemctl", 4)
            return timer() if unit.endswith(".timer") else service()
        report = collect(query)
        self.assertEqual(report["state"], "failed")
        self.assertEqual(report["jobs"][0]["state"], "unknown")
        self.assertEqual(len(report["jobs"]), len(JOBS))

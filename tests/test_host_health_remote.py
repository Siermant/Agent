import json
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from global_agent.host_health import JOBS, DEPENDENT
from global_agent.host_health_remote import summarize, publish
from global_agent import remote_diag

class HostHealthRemoteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "health.json"
        self.token = Path(self.tmp.name) / "token"
        self.token.write_text("test-only-token")
        self.now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
        self.report = {"schema":2, "research_only":True, "real_trading":False,
                       "checked_utc":self.now.isoformat(), "state":"ok",
                       "secret":"never-export",
                       "jobs":[{"job":j,"kind":"scheduled" if j in JOBS else "dependent",
                                "state":"ok","raw":"never-export"} for j in JOBS + DEPENDENT]}
    def write(self):
        self.path.write_text(json.dumps(self.report))
    def test_allowlist(self):
        self.write()
        out = summarize(self.path,self.now)
        self.assertEqual(len(out["jobs"]),16)
        self.assertNotIn("never-export",json.dumps(out))
    def test_stale(self):
        self.write()
        with self.assertRaises(ValueError):
            summarize(self.path,self.now + timedelta(minutes=13))
    def test_unsafe_flags(self):
        self.report["real_trading"] = True
        self.write()
        with self.assertRaises(ValueError):
            summarize(self.path,self.now)
    def test_duplicate(self):
        self.report["jobs"][1] = self.report["jobs"][0]
        self.write()
        with self.assertRaises(ValueError):
            summarize(self.path,self.now)
    def test_failed_health_is_publishable(self):
        self.report["jobs"][0]["state"] = "failed"
        self.report["state"] = "failed"
        self.write()
        self.assertEqual(summarize(self.path,self.now)["state"],"failed")
    def test_conflict_retry(self):
        self.write()
        calls=[]
        class Sink:
            def __init__(self, token):
                pass
            def send(self,key,report):
                calls.append((key,remote_diag.FILES[key]))
                if len(calls)==1:
                    raise HTTPError("https://example.invalid",409,"conflict",{},None)
        publish(self.path,self.token,self.now,Sink,lambda n:None)
        self.assertEqual(calls,[("host_health","host-health.json")]*2)
        self.assertNotIn("host_health",remote_diag.FILES)
    def test_no_retry_auth_failure(self):
        self.write()
        calls=[]
        class Sink:
            def __init__(self,token):
                pass
            def send(self,key,report):
                calls.append(key)
                raise HTTPError("https://example.invalid",403,"forbidden",{},None)
        with self.assertRaises(HTTPError):
            publish(self.path,self.token,self.now,Sink,lambda n:None)
        self.assertEqual(calls,["host_health"])
        self.assertNotIn("host_health",remote_diag.FILES)

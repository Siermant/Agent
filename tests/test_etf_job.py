import json,tempfile,unittest
from datetime import timedelta
from pathlib import Path
import test_etf_reference as fixtures
from global_agent.etf_job import refresh
from global_agent.etf_remote import summarize,publish
from global_agent.etf_reference import reference

class ETFJobTests(unittest.TestCase):
    def test_refresh_and_publish(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            fetch=fixtures.ETFReferenceTests().run_reference
            now=fixtures.NOW
            report=refresh(root,fetch)
            self.assertEqual(report['qualified_count'],4)
            self.assertEqual((root/'etf.json').stat().st_mode&0o777,0o644)
            token=root/'token';token.write_text('fixture')
            calls=[]
            class Sink:
                def __init__(self,t):self.token=t
                def send(self,k,p):calls.append((k,p))
            report['secret']='NEVER_EXPORT'
            (root/'etf.json').write_text(json.dumps(report))
            out=publish(root,token,now,sink_factory=Sink)
            self.assertEqual(out['state'],'reference_review')
            self.assertEqual(out['qualified_count'],4)
            self.assertEqual(calls,[('etf',out)])
            self.assertNotIn('NEVER_EXPORT',json.dumps(out))
            self.assertEqual(summarize(root,now+timedelta(days=2))['state'],'stale')
            report['references'][0]['reference_value_pln']='1'
            (root/'etf.json').write_text(json.dumps(report))
            self.assertEqual(summarize(root,now)['state'],'unavailable')
            def fail():raise RuntimeError('fixture')
            self.assertEqual(refresh(root,fail,clock=lambda:now)['state'],'failed')
            self.assertEqual(summarize(root,now)['state'],'failed')
    def test_fixed_anchor_beyond_rolling_window(self):
        now=fixtures.NOW+timedelta(days=150)
        seen=[]
        def general(start,end):
            seen.append((start,end))
            raise RuntimeError('stop before data fetch')
        with self.assertRaises(RuntimeError):
            reference(None,None,general,None,None,now,fixtures.ANCHOR)
        self.assertEqual(seen[0][0],fixtures.ANCHOR)
        with self.assertRaises(ValueError):
            reference(None,None,general,None,None,now+timedelta(days=365),fixtures.ANCHOR)
        self.assertEqual(len(seen),1)

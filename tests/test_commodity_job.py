import json,tempfile,unittest
from datetime import timedelta
from pathlib import Path
import test_commodity_reference as fixtures
import test_etf_reference as dates
from global_agent.commodity_job import refresh,health,validate
from global_agent.commodity_remote import publish
from global_agent.remote_diag import FILES

class CommodityJobTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        self.now=dates.NOW
        self.report=fixtures.CommodityReferenceTests().run_reference()
    def test_local_values_remote_health(self):
        r=refresh(self.root,lambda:self.report,lambda:self.now)
        self.assertEqual(r['qualified_count'],4)
        self.assertIn('last_close_usd',r['references'][0])
        self.assertEqual((self.root/'commodity.json').stat().st_mode&0o777,0o644)
        h=health(self.root,self.now)
        self.assertEqual(h['state'],'ok')
        self.assertEqual(h['qualified_count'],4)
        raw=json.dumps(h)
        for key in ('last_close_usd','return_60_pln_pct','fx_date','max_close_drawdown_60_pct'):
            self.assertNotIn(key,raw)
        self.assertTrue(h['market_values_local_only'])
    def test_partial_and_failure(self):
        a=self.report['references'][0]
        a['state']='unavailable';a['reason']='qualification_failed'
        self.report['qualified_count']=3
        r=refresh(self.root,lambda:self.report,lambda:self.now)
        self.assertNotIn('last_close_usd',r['references'][0])
        self.assertEqual(health(self.root,self.now)['state'],'partial')
        self.report['real_trading']=True
        self.assertEqual(refresh(self.root,lambda:self.report,lambda:self.now)['state'],'failed')
        self.assertEqual(health(self.root,self.now)['state'],'failed')
    def test_stale_and_duplicate(self):
        refresh(self.root,lambda:self.report,lambda:self.now)
        self.assertEqual(health(self.root,self.now+timedelta(days=2))['state'],'unavailable_or_stale')
        self.report['references'][1]=self.report['references'][0]
        with self.assertRaises(ValueError):validate(self.report,self.now)
    def test_publisher_allowlist(self):
        self.report['secret']='NEVER_PUBLISH'
        refresh(self.root,lambda:self.report,lambda:self.now)
        token=self.root/'token';token.write_text('fixture')
        sent=[]
        class Sink:
            def __init__(self,t):assert t=='fixture'
            def send(self,k,r):
                assert FILES[k]=='commodity-health.json'
                sent.append(r)
        r=publish(self.root,token,self.now,Sink)
        self.assertEqual(sent,[r])
        self.assertNotIn('commodity_health',FILES)
        self.assertNotIn('NEVER_PUBLISH',json.dumps(r))
        self.assertNotIn('fixture',json.dumps(r))

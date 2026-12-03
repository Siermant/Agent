import json
import unittest
from datetime import timedelta
from global_agent.crypto_shadow import initialize
from global_agent.crypto_shadow_remote import summarize,publish
from global_agent.paper_live import UNIVERSE
import test_crypto_shadow as fixtures

class ShadowRemoteTests(unittest.TestCase):
    setUp=fixtures.ShadowTests.setUp
    context=fixtures.ShadowTests.context
    quotes=fixtures.ShadowTests.quotes
    step=fixtures.ShadowTests.step
    def write(self,r):
        (self.root/'shadow.json').write_text(json.dumps(r))
    def test_publish_valid_report_and_reject_bad_equity(self):
        initialize(self.root,self.now-timedelta(minutes=1))
        r=self.step();r['secret']='NEVER_EXPORT'
        self.write(r)
        token=self.root/'token';token.write_text('fixture')
        calls=[]
        class Sink:
            def __init__(self,t):self.token=t
            def send(self,k,p):calls.append((k,p))
        out=publish(self.root,token,self.now,sink_factory=Sink)
        self.assertEqual(out['state'],'shadow_review')
        self.assertEqual(calls,[('shadow',out)])
        self.assertEqual(len(out['cohorts']),3)
        self.assertNotIn('NEVER_EXPORT',json.dumps(out))
        self.assertEqual(summarize(self.root,self.now+timedelta(hours=9))['state'],'stale')
        r['cohorts']['core_baseline']['accounts'][0]['cash_pln']='20001'
        self.write(r)
        self.assertEqual(summarize(self.root,self.now)['state'],'unavailable')
    def test_missing_expanded_and_initialized(self):
        r=initialize(self.root,self.now-timedelta(minutes=1))
        self.write(r)
        self.assertEqual(summarize(self.root,self.now)['state'],'initialized')
        self.symbols=UNIVERSE
        r=self.step();self.write(r)
        out=summarize(self.root,self.now)
        self.assertEqual(out['state'],'shadow_review')
        self.assertEqual(out['cohorts']['expanded_btc_gate']['state'],'incomplete_inputs')
        self.assertIsNone(out['cohorts']['expanded_btc_gate']['accounts'][0]['valued_at'])
        r['eligible_for_orders']=True
        self.write(r)
        self.assertEqual(summarize(self.root,self.now)['state'],'unavailable')

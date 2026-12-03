import json
import tempfile
import unittest
from pathlib import Path
from datetime import timedelta
from global_agent.rebalance_remote import summarize,publish
from global_agent.rebalance_preview import FLAGS,propose
from ops.rebalance_job import export
from test_rebalance_preview import prepared,new_plan,current_snapshot,LATER
from test_global_paper_initial import NOW

class RebalanceRemoteTests(unittest.TestCase):
    def test_cooldown_publish(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            r=dict(FLAGS,state='cooldown',checked_utc=NOW.isoformat(),
                   earliest_review_utc=(NOW+timedelta(days=7)).isoformat(),
                   quote_source='alpaca_delayed_sip_latest',quote_delay_seconds=900,
                   secret='NEVER_EXPORT')
            export(root,r)
            token=root/'token';token.write_text('fixture')
            calls=[]
            class Sink:
                def __init__(self,t):self.token=t
                def send(self,k,p):calls.append((k,p))
            out=publish(root,token,NOW,sink_factory=Sink)
            self.assertEqual(out['state'],'cooldown')
            self.assertEqual(calls,[('rebalance',out)])
            self.assertNotIn('NEVER_EXPORT',json.dumps(out))
            self.assertEqual(summarize(root,NOW+timedelta(days=2))['state'],'stale')
            r['real_trading']=True
            export(root,r)
            self.assertEqual(summarize(root,NOW)['state'],'unavailable')

    def test_full_preview_and_tampered_turnover(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            receipt,h=prepared(t)
            r=propose(receipt,h,new_plan(LATER),current_snapshot(LATER),{},LATER)
            r.update(earliest_review_utc=(NOW+timedelta(days=7)).isoformat(),
                     audit_checked_utc=(LATER-timedelta(minutes=1)).isoformat())
            export(root,r)
            out=summarize(root,LATER)
            self.assertEqual(out['state'],'rebalance_preview')
            self.assertEqual(len(out['accounts']),5)
            self.assertEqual([x['side'] for x in out['accounts'][0]['proposed_changes']],['sell','buy'])
            self.assertFalse(out['eligible_for_orders'])
            r['accounts'][0]['turnover_pln']='20000'
            export(root,r)
            self.assertEqual(summarize(root,LATER)['state'],'unavailable')

    def test_corporate_block_and_failure(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            receipt,h=prepared(t)
            r=propose(receipt,h,new_plan(LATER),current_snapshot(LATER),{'WMT':['unresolved_dividend']},LATER)
            r.update(earliest_review_utc=(NOW+timedelta(days=7)).isoformat(),audit_checked_utc=LATER.isoformat())
            export(root,r)
            out=summarize(root,LATER)
            self.assertEqual(out['state'],'rebalance_preview')
            self.assertEqual(out['accounts'][0]['held_corporate_blocks'],{'WMT':['unresolved_dividend']})
            self.assertFalse(out['accounts'][0]['proposed_changes'])
            export(root,dict(FLAGS,state='failed',checked_utc=LATER.isoformat(),error_type='SECRET'))
            out=summarize(root,LATER)
            self.assertEqual(out['state'],'failed')
            self.assertNotIn('SECRET',json.dumps(out))

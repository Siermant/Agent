import tempfile,json
import unittest
from pathlib import Path
from datetime import timedelta
from global_agent.dividend_remote import summarize,publish
from global_agent.dividend_register import record as register
from global_agent.dividend_verified import verified
from global_agent.corporate_audit import record
from global_agent.rebalance_preview import read_audit
from ops.dividend_job import export
from test_dividend_verified import opening,feed,declaration,AT

class DividendRemoteTests(unittest.TestCase):
    def test_publish_only_validated_fields(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);receipt=opening(root);r=feed(declaration())
            record(root,r,AT)
            result=register(root,verified(receipt,r,read_audit(root/'corporate-audit.db',AT),AT))
            result['secret']='NEVER_EXPORT'
            export(root,result)
            token=root/'token';token.write_text('fixture')
            calls=[]
            class Sink:
                def __init__(self,t):self.token=t
                def send(self,k,p):calls.append((k,p))
            out=publish(root,token,AT,sink_factory=Sink)
            self.assertEqual(out['state'],'entitlement_register')
            self.assertEqual(out['registered_entitlements'],4)
            self.assertEqual(out['accounts']['A:global']['pending_gross_usd'],'2.65')
            self.assertEqual(calls,[('dividends',out)])
            self.assertNotIn('NEVER_EXPORT',json.dumps(out))
            self.assertNotIn('event_id',out['events'][0])
            self.assertNotIn('evidence',out['events'][0])
            self.assertFalse(out['accounting_enabled'])
            self.assertEqual(summarize(root,AT+timedelta(days=2))['state'],'stale')
            result['accounts']['A:global']['pending_gross_usd']='99'
            export(root,result)
            self.assertEqual(summarize(root,AT)['state'],'unavailable')
    def test_missing_and_failed_reports(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            self.assertEqual(summarize(root,AT)['state'],'unavailable')
            from global_agent.dividend_remote import FLAGS
            export(root,dict(FLAGS,state='failed',checked_utc=AT.isoformat()))
            self.assertEqual(summarize(root,AT)['state'],'failed')

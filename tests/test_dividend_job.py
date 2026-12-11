import tempfile,json
import unittest
from pathlib import Path
from datetime import timedelta
from unittest.mock import patch
from global_agent.corporate_audit import record
from global_agent.dividend_register import record as register
from global_agent.dividend_verified import verified
from global_agent.rebalance_preview import read_audit
from ops.dividend_job import job,export
from test_dividend_verified import opening,feed,declaration,AT
from test_corporate_actions import payload

class DividendJobTests(unittest.TestCase):
    def test_scheduled_snapshot_and_export(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            receipt=opening(root)
            r=feed(declaration())
            record(root,r,AT)
            register(root,verified(receipt,r,read_audit(root/'corporate-audit.db',AT),AT))
            sources=(root/'global-paper.db',root/'corporate-audit.db')
            before=[p.read_bytes() for p in sources]
            now=AT+timedelta(minutes=15)
            calls=[]
            def request(params):
                calls.append(params)
                # Respect provider process-date pagination/window.
                return payload({'cash_dividends':[declaration()]} if params['start']<='2026-12-15'<=params['end'] else {})
            out=job(root,request,sources=sources,clock=lambda:now,candidate_directory=root)
            self.assertEqual(out['registered_entitlements'],4)
            self.assertEqual(out['review_required'],0)
            self.assertEqual(out['accounts']['A:global']['pending_gross_usd'],'2.65')
            candidates=json.loads((root/'dividend-candidates.json').read_text())
            self.assertEqual(candidates['state'],'candidate_review')
            self.assertEqual(candidates['candidate_count'],4)
            self.assertEqual(candidates['unique_event_count'],1)
            self.assertEqual(candidates['issuer_evidence_required'],0)
            self.assertTrue(calls)
            self.assertTrue(all('KO' in p['symbols'].split(',') for p in calls))
            self.assertTrue(all(len(p['symbols'].split(','))>1 for p in calls))
            self.assertEqual(before,[p.read_bytes() for p in sources])
            export(root,out)
            self.assertEqual(json.loads((root/'dividends.json').read_text()),out)
            self.assertEqual((root/'dividends.json').stat().st_mode&0o777,0o644)
            with self.assertRaisesRegex(ValueError,'Recent corporate audit'):
                job(root,request,sources=sources,clock=lambda:AT+timedelta(hours=4))
    def test_refuse_missing_register(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaisesRegex(ValueError,'Existing register'):
                job(Path(t),lambda p:None,sources=())

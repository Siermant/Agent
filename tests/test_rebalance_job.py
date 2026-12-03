import tempfile,json
import unittest
from pathlib import Path
from datetime import timedelta,date
from global_agent.corporate_audit import record
from global_agent.corporate_actions import scan
from global_agent.equity_quotes import SYMBOLS
from ops.rebalance_job import job,export
from test_rebalance_preview import prepared,new_plan,current_snapshot,LATER
from test_global_paper_initial import NOW
from test_corporate_actions import event,payload

class RebalanceJobTests(unittest.TestCase):
    def test_cooldown_does_not_fetch(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            prepared(t)
            r=scan(lambda _:payload({}),SYMBOLS,date(2026,11,20),date(2026,12,20))
            record(root,r,NOW)
            def unexpected(*a):raise AssertionError('No market requests during cooldown')
            out=job('fixture','fixture',sources=(root/'global-paper.db',root/'corporate-audit.db'),
                    clock=lambda:NOW,audit_scan=unexpected,plan_scan=unexpected,quote_scan=unexpected)
            self.assertEqual(out['state'],'cooldown')
            self.assertFalse(out['eligible_for_orders'])
            export(root,out)
            self.assertEqual(json.loads((root/'rebalance.json').read_text()),out)
    def test_scheduled_preview_and_block(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);prepared(t)
            e=event(symbol='WMT',currency='',ex_date='2026-12-01',payable_date='2026-12-15',process_date='2026-12-15')
            r=scan(lambda _:payload({'cash_dividends':[e]}),SYMBOLS,date(2026,11,20),date(2026,12,20))
            record(root,r,LATER)
            sources=(root/'global-paper.db',root/'corporate-audit.db')
            before=[p.read_bytes() for p in sources]
            def quotes(symbols):
                s=current_snapshot(LATER)
                s['quotes']={k:s['quotes'][k] for k in symbols}
                return s
            out=job('fixture','fixture',sources=sources,clock=lambda:LATER,audit_scan=lambda:r,
                    plan_scan=lambda:new_plan(LATER),quote_scan=quotes)
            self.assertEqual(out['state'],'rebalance_preview')
            self.assertFalse(out['rebalance_enabled'])
            for a in out['accounts'][:-1]:
                self.assertEqual(a['state'],'held_corporate_event_review')
                self.assertIn('WMT',a['held_corporate_blocks'])
                self.assertFalse(a['proposed_changes'])
            self.assertEqual(before,[p.read_bytes() for p in sources])

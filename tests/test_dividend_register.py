import tempfile
import unittest
from pathlib import Path
from datetime import timedelta
from global_agent.dividend_register import record as register,PENDING,DUE,REVIEW
from global_agent.dividend_verified import verified
from global_agent.corporate_audit import record
from global_agent.rebalance_preview import read_audit
from test_dividend_verified import declaration,feed,opening,AT,NOW

class DividendRegisterTests(unittest.TestCase):
    def test_pending_repeat_due_and_no_cash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);receipt=opening(root)
            path=root/'global-paper.db';before=path.read_bytes()
            r=feed(declaration())
            record(root,r,AT)
            v=verified(receipt,r,read_audit(root/'corporate-audit.db',AT),AT)
            x=register(root,v)
            self.assertEqual(x['registered_entitlements'],4)
            self.assertEqual(x['accounts']['A:global']['pending_gross_usd'],'2.65')
            self.assertTrue(register(root,v)['repeated_review'])
            due=NOW+timedelta(days=18)
            record(root,r,due)
            x=register(root,verified(receipt,r,read_audit(root/'corporate-audit.db',due),due))
            self.assertEqual(x['registered_entitlements'],4)
            self.assertEqual(x['accounts']['A:global']['pending_gross_usd'],'0')
            self.assertEqual(x['accounts']['A:global']['due_unreconciled_gross_usd'],'2.65')
            self.assertFalse(x['payment_confirmed'])
            self.assertFalse(x['accounting_enabled'])
            self.assertEqual(path.read_bytes(),before)
            with self.assertRaises(ValueError):register(root,v)
    def test_disappearing_event_stays_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);receipt=opening(root)
            r=feed(declaration())
            record(root,r,AT)
            register(root,verified(receipt,r,read_audit(root/'corporate-audit.db',AT),AT))
            later=AT+timedelta(minutes=1)
            missing=feed()
            record(root,missing,later)
            x=register(root,verified(receipt,missing,read_audit(root/'corporate-audit.db',later),later))
            self.assertEqual(x['review_required'],4)
            self.assertEqual(x['accounts']['A:global']['frozen_gross_usd'],'2.65')
            later+=timedelta(minutes=1)
            record(root,r,later)
            x=register(root,verified(receipt,r,read_audit(root/'corporate-audit.db',later),later))
            self.assertEqual(x['review_required'],4)
            self.assertEqual(x['accounts']['A:global']['pending_gross_usd'],'0')
    def test_bad_totals_and_conflicting_same_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);receipt=opening(root)
            r=feed(declaration());record(root,r,AT)
            v=verified(receipt,r,read_audit(root/'corporate-audit.db',AT),AT)
            register(root,v)
            v['extra']='different'
            with self.assertRaises(ValueError):register(root,v)
            v['accounts']['A:global']['verified_gross_usd']='99'
            with self.assertRaises(ValueError):register(root,v)

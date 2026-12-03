import tempfile
import unittest
from pathlib import Path
from datetime import date,timedelta
from global_agent.dividend_verified import verified,EVIDENCE
from global_agent.corporate_audit import record
from global_agent.rebalance_preview import read_audit
from global_agent.corporate_actions import scan
from global_agent.equity_quotes import SYMBOLS
from global_agent.global_paper_initial import open_initial
from test_global_paper_initial import plan,snapshot,NOW
from test_corporate_actions import event,payload

IDENT=next(iter(EVIDENCE))
AT=NOW+timedelta(days=6)
def declaration(**kw):
    d=dict(id=IDENT,symbol='KO',rate='0.53',currency='',foreign=False,special=False,
           ex_date='2026-12-01',record_date='2026-12-01',payable_date='2026-12-15',process_date='2026-12-15')
    return event(**dict(d,**kw))
def feed(*rows):
    return scan(lambda _:payload({'cash_dividends':list(rows)}),SYMBOLS,date(2026,11,20),date(2026,12,20))
def opening(root):
    p=plan()
    p['instruments'][0].update(ticker='KO',mic='XNYS')
    for a in p['plans'][:-1]:a['allocations'][0]['instrument_id']='alpaca:XNYS:KO'
    return open_initial(root,p,snapshot(),lambda:NOW)

class VerifiedDividendTests(unittest.TestCase):
    def test_confirmed_pending_and_not_paid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);receipt=opening(root)
            path=root/'global-paper.db';before=path.read_bytes()
            r=feed(declaration())
            record(root,r,AT)
            result=verified(receipt,r,read_audit(root/'corporate-audit.db',AT),AT)
            self.assertEqual(result['accounts']['A:global']['pending_payment_usd'],'2.65')
            self.assertEqual(result['accounts']['E:global']['verified_gross_usd'],'0')
            self.assertEqual(result['events'][0]['currency_basis'],'issuer_verified_usd')
            self.assertFalse(result['accounting_enabled'])
            due=NOW+timedelta(days=18)
            record(root,r,due)
            result=verified(receipt,r,read_audit(root/'corporate-audit.db',due),due)
            self.assertEqual(result['accounts']['A:global']['payment_date_reached_unreconciled_usd'],'2.65')
            self.assertFalse(result['payment_confirmed'])
            self.assertEqual(path.read_bytes(),before)
    def test_unmatched_and_historical_changes_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);receipt=opening(root)
            r=feed(declaration())
            changed=feed(declaration(rate='0.54'))
            record(root,r,AT)
            audit=read_audit(root/'corporate-audit.db',AT)
            result=verified(receipt,changed,audit,AT)
            self.assertEqual(result['accounts']['A:global']['verified_gross_usd'],'0')
            record(root,changed,AT+timedelta(minutes=1))
            record(root,r,AT+timedelta(minutes=2))
            audit=read_audit(root/'corporate-audit.db',AT+timedelta(minutes=2))
            result=verified(receipt,r,audit,AT+timedelta(minutes=2))
            self.assertEqual(result['accounts']['A:global']['verified_gross_usd'],'0')
            self.assertEqual(result['events'][0]['verification_state'],'review_required')
    def test_unreviewed_id_and_duplicate_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);receipt=opening(root)
            unknown=declaration(id='aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa')
            r=feed(declaration(),unknown)
            record(root,r,AT)
            result=verified(receipt,r,read_audit(root/'corporate-audit.db',AT),AT)
            self.assertEqual(result['accounts']['A:global']['verified_gross_usd'],'0')
            self.assertFalse(result['payment_confirmed'])

import tempfile
import unittest
from pathlib import Path
from datetime import date,datetime,timedelta,timezone
from decimal import Decimal as D
from global_agent.dividend_verified import verified,EVIDENCE
from global_agent.corporate_audit import record
from global_agent.rebalance_preview import read_audit
from global_agent.corporate_actions import scan
from global_agent.equity_quotes import SYMBOLS
from global_agent.global_paper_initial import open_initial
from test_global_paper_initial import plan,snapshot,NOW
from test_corporate_actions import event,payload

NOW_REVIEW=datetime(2026,12,11,8,50,tzinfo=timezone.utc)
WMT="1142920f-bf23-4709-8d99-bfaef32a83d4"
KO="3eb664bd-d7c5-43b0-bf39-c2bc8e07b672"
PEP="4659b2eb-67c5-48de-9ec1-a26d68fd7f16"

def declaration(ident,symbol,rate,ex,record,pay):
    return event(id=ident,symbol=symbol,rate=rate,currency='',foreign=False,special=False,
        ex_date=ex,record_date=record,payable_date=pay,process_date=pay)

def feed(*rows):
    # The real provider applies process-date filters to each <=60-day chunk.
    # Mirror that contract so a fixture row is not returned on every page.
    def get(params):
        start=date.fromisoformat(params["start"])
        end=date.fromisoformat(params["end"])
        selected=[r for r in rows
                  if start<=date.fromisoformat(r["process_date"])<=end]
        return payload({"cash_dividends":selected})
    return scan(get,SYMBOLS,date(2026,8,1),date(2027,1,10))

def opening_multi(root):
    p=plan()
    instruments=[
        ("WMT","XNAS"),("KO","XNYS"),("PEP","XNAS")
    ]
    for ticker,mic in instruments:
        if ticker!="WMT":
            p["instruments"].append({
                "mic":mic,"ticker":ticker,"research_eligible":True,
                "sector_assumed":"consumer_staples","iex_turnover_20_pln":"10000000"
            })
    # Mirror the actual opening quantities used by the current paper portfolios:
    # WMT 4 shares in A-D, KO 5 shares in A-D, PEP 3 shares in B-C only.
    notionals={"WMT":"1608.00","KO":"2243.51","PEP":"1205.50"}
    for row in p["plans"][:-1]:
        account=row["account"]
        tickers=["WMT","KO"]+(["PEP"] if account in ("B:global","C:global") else [])
        allocations=[
            dict(instrument_id=f"alpaca:{dict(instruments)[ticker]}:{ticker}",
                 sector="consumer_staples",notional_pln=notionals[ticker],
                 estimated_entry_cost_pln="4.49")
            for ticker in tickers
        ]
        allocated=sum((float(a["notional_pln"]) for a in allocations),0.0)
        costs=4.49*len(allocations)
        row["allocations"]=allocations
        row.update(allocated_pln=f"{allocated:.2f}",
                   estimated_cost_pln=f"{costs:.2f}",
                   cash_pln=f"{50000-allocated-costs:.2f}")
    return open_initial(root,p,snapshot(),lambda:NOW)

def current_rows():
    return (
        declaration(WMT,"WMT","0.2475","2026-12-11","2026-12-11","2027-01-04"),
        declaration(KO,"KO","0.53","2026-12-01","2026-12-01","2026-12-15"),
        declaration(PEP,"PEP","1.48","2026-12-04","2026-12-04","2027-01-06")
    )

class MultiIssuerDividendTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.receipt=opening_multi(self.root)

    def verify(self,report,at=NOW_REVIEW):
        record(self.root,report,at)
        audit=read_audit(self.root/"corporate-audit.db",at)
        return verified(self.receipt,report,audit,at),audit

    def test_wmt_ko_pep_issuer_evidence_and_totals(self):
        report=feed(*current_rows())
        result,_=self.verify(report)
        self.assertEqual(len(result["events"]),10)
        quantities={(f["account"],f["instrument_id"].split(":")[-1]):f["quantity"]
                    for f in self.receipt["fills"]}
        expected={(f"{a}:global","WMT"):"4" for a in "ABCD"}
        expected.update({(f"{a}:global","KO"):"5" for a in "ABCD"})
        expected.update({(f"{a}:global","PEP"):"3" for a in "BC"})
        self.assertEqual(quantities,expected)
        self.assertEqual(D(result["accounts"]["A:global"]["verified_gross_usd"]),D("3.64"))
        self.assertEqual(D(result["accounts"]["B:global"]["verified_gross_usd"]),D("8.08"))
        self.assertEqual(D(result["accounts"]["C:global"]["verified_gross_usd"]),D("8.08"))
        self.assertEqual(D(result["accounts"]["D:global"]["verified_gross_usd"]),D("3.64"))
        self.assertEqual(sum((D(v["verified_gross_usd"]) for v in result["accounts"].values()),D("0")),D("23.44"))
        self.assertTrue(all(r["verification_state"]=="issuer_verified_pending_payment"
                            for r in result["events"]))
        self.assertFalse(result["payment_confirmed"])
        self.assertFalse(result["accounting_enabled"])

    def test_historical_different_ex_dates_do_not_block_current_events(self):
        old=feed(
            declaration("bfd86d62-221d-4a80-b2ce-f852affca7d6","PEP","1.48",
                        "2026-09-04","2026-09-04","2026-09-30"),
            declaration("6b00a8f2-fcdd-4978-89a5-309416887065","KO","0.53",
                        "2026-09-15","2026-09-15","2026-10-01")
        )
        record(self.root,old,NOW_REVIEW-timedelta(minutes=1))
        current=feed(*current_rows())
        record(self.root,current,NOW_REVIEW)
        audit=read_audit(self.root/"corporate-audit.db",NOW_REVIEW)
        self.assertEqual(len(audit["unresolved"]),2)
        result=verified(self.receipt,current,audit,NOW_REVIEW)
        self.assertEqual(D(result["accounts"]["B:global"]["verified_gross_usd"]),D("8.08"))
        self.assertTrue(all(r["verification_state"]=="issuer_verified_pending_payment"
                            for r in result["events"]))

    def test_wrong_pep_rate_is_not_verified(self):
        rows=list(current_rows())
        rows[2]=declaration(PEP,"PEP","1.49","2026-12-04","2026-12-04","2027-01-06")
        result,_=self.verify(feed(*rows))
        self.assertEqual(D(result["accounts"]["B:global"]["verified_gross_usd"]),D("3.64"))
        pep=[r for r in result["events"] if r["ticker"]=="PEP"]
        self.assertTrue(all(r["verification_state"]=="review_required" for r in pep))

    def test_unknown_event_id_not_verified(self):
        rows=list(current_rows())
        rows[2]=declaration("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","PEP","1.48",
                            "2026-12-04","2026-12-04","2027-01-06")
        result,_=self.verify(feed(*rows))
        self.assertEqual(D(result["accounts"]["B:global"]["verified_gross_usd"]),D("3.64"))
        pep=[r for r in result["events"] if r["ticker"]=="PEP"]
        self.assertTrue(all(r["verification_state"]=="issuer_evidence_missing" for r in pep))

    def test_missing_currency_only_allowed_with_exact_issuer_match(self):
        rows=list(current_rows())
        rows[0]=declaration(WMT,"WMT","0.2476","2026-12-11","2026-12-11","2027-01-04")
        result,_=self.verify(feed(*rows))
        wmt=[r for r in result["events"] if r["ticker"]=="WMT"]
        self.assertTrue(all(r["verification_state"]=="review_required" for r in wmt))
        self.assertEqual(D(result["accounts"]["A:global"]["verified_gross_usd"]),D("2.65"))

import tempfile
import unittest
from pathlib import Path
from global_agent.dividend_discovery import discover
from global_agent.dividend_verified import verified
from global_agent.corporate_audit import record
from global_agent.rebalance_preview import read_audit
from test_dividend_multi_issuer import (
    opening_multi,feed,current_rows,NOW_REVIEW,declaration,WMT
)

class DividendDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.receipt=opening_multi(self.root)

    def run_discovery(self,rows):
        report=feed(*rows)
        record(self.root,report,NOW_REVIEW)
        audit=read_audit(self.root/"corporate-audit.db",NOW_REVIEW)
        verification=verified(self.receipt,report,audit,NOW_REVIEW)
        return discover(self.receipt,report,audit,NOW_REVIEW,verification)

    def test_discovers_all_held_symbols_and_issuer_verified_rows(self):
        result=self.run_discovery(current_rows())
        self.assertEqual(result["held_symbols"],["KO","PEP","WMT"])
        self.assertEqual(result["candidate_count"],10)
        self.assertEqual(result["unique_event_count"],3)
        self.assertEqual(result["counts"]["issuer_verified_pending_payment"],10)
        self.assertEqual(result["issuer_evidence_required"],0)
        self.assertEqual(result["review_required"],0)
        self.assertFalse(result["accounting_enabled"])
        self.assertFalse(result["cash_posting_allowed"])
        self.assertFalse(result["coverage_guaranteed"])

    def test_unknown_provider_id_is_queued_without_usd_credit(self):
        rows=list(current_rows())
        rows[0]=declaration("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","WMT",
                            "0.2475","2026-12-11","2026-12-11","2027-01-04")
        result=self.run_discovery(rows)
        wmt=[e for e in result["events"] if e["ticker"]=="WMT"]
        self.assertEqual(len(wmt),4)
        self.assertTrue(all(e["verification_state"]=="issuer_evidence_required" for e in wmt))
        self.assertTrue(all(e["gross_usd"] is None for e in wmt))
        self.assertTrue(all(e["issuer_verified_rate_usd"] is None for e in wmt))
        self.assertTrue(all(e["reported_rate"]=="0.2475" for e in wmt))
        self.assertEqual(len({e["candidate_key"] for e in wmt}),1)

    def test_provider_event_id_change_keeps_same_candidate_key(self):
        first=self.run_discovery(list(current_rows()))
        key1={e["candidate_key"] for e in first["events"] if e["ticker"]=="WMT"}
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            receipt=opening_multi(root)
            rows=list(current_rows())
            rows[0]=declaration("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","WMT",
                                "0.2475","2026-12-11","2026-12-11","2027-01-04")
            report=feed(*rows)
            record(root,report,NOW_REVIEW)
            audit=read_audit(root/"corporate-audit.db",NOW_REVIEW)
            verification=verified(receipt,report,audit,NOW_REVIEW)
            second=discover(receipt,report,audit,NOW_REVIEW,verification)
            key2={e["candidate_key"] for e in second["events"] if e["ticker"]=="WMT"}
        self.assertEqual(key1,key2)

    def test_overlapping_provider_events_are_separate_review_items(self):
        rows=list(current_rows())
        rows.append(declaration("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","WMT",
                                "0.2475","2026-12-11","2026-12-11","2027-01-04"))
        result=self.run_discovery(rows)
        wmt=[e for e in result["events"] if e["ticker"]=="WMT"]
        self.assertEqual(len(wmt),8)
        self.assertTrue(all(e["verification_state"]=="review_required" for e in wmt))
        self.assertEqual(len({e["candidate_key"] for e in wmt}),2)
        self.assertEqual(result["review_required"],8)

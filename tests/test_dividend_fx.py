import unittest
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError
from global_agent.dividend_fx import reference

AT=datetime(2026,12,7,15,tzinfo=timezone.utc)

def payload(*rows):
    return {"table":"A","code":"USD","rates":[{"effectiveDate":d,"mid":v} for d,v in rows]}

class DividendFXTests(unittest.TestCase):
    def call(self,request,at=AT):
        return reference(at,request=request,clock=lambda:AT)

    def test_weekend_latest_prior_day(self):
        calls=[]
        def fetch(url):
            calls.append(url)
            return payload(("2026-12-03","4.1"),("2026-12-04","4.2"))
        r=self.call(fetch)
        self.assertEqual(r["fx_date"],"2026-12-04")
        self.assertEqual(r["pln_per_usd"],"4.2")
        self.assertIn("/2026-11-30/2026-12-06/",calls[0])
        self.assertEqual(r["fx_available_at"],"2026-12-04T23:00:00+00:00")
        self.assertFalse(r["cash_posting_allowed"])

    def test_same_day_rejected(self):
        with self.assertRaises(ValueError):
            self.call(lambda _:payload(("2026-12-07","4.2")))

    def test_no_rates(self):
        with self.assertRaises(ValueError):
            self.call(lambda _:payload())

    def test_future_processing_rejected_before_fetch(self):
        with self.assertRaises(ValueError):
            self.call(lambda _:self.fail("Network must not be used"),AT+timedelta(seconds=1))

    def test_wrong_currency(self):
        with self.assertRaises(ValueError):
            self.call(lambda _:dict(payload(("2026-12-04","4.2")),code="EUR"))

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            self.call(lambda _:payload(("2026-12-04","4.2"),("2026-12-04","4.3")))

    def test_http_failure_not_replaced_with_default(self):
        def fetch(_):
            raise HTTPError("https://example.invalid",503,"Unavailable",{},None)
        with self.assertRaises(HTTPError):
            self.call(fetch)

    def test_new_york_date_not_polish_date(self):
        at=datetime(2026,12,7,2,tzinfo=timezone.utc)
        calls=[]
        def fetch(url):
            calls.append(url)
            return payload(("2026-12-04","4.2"))
        r=self.call(fetch,at)
        self.assertEqual(r["simulation_date"],"2026-12-06")
        self.assertIn("/2026-11-29/2026-12-05/",calls[0])

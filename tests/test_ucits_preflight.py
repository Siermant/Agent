import unittest
from datetime import datetime,timezone,date,timedelta
from decimal import Decimal as D
from global_agent.ucits_preflight import CATALOG,qualify

NOW=datetime(2026,12,3,12,tzinfo=timezone.utc)

class UCITSPreflightTests(unittest.TestCase):
    def request(self,path,p):
        if path=='exchange-symbol-list/XETRA':
            return [dict(Code=s,Isin=x[0],Exchange='XETRA',Currency='EUR',Type='ETF') for s,x in CATALOG.items()]
        start,end=date.fromisoformat(p['from']),date.fromisoformat(p['to'])
        days=[start+timedelta(days=i) for i in range((end-start).days+1)]
        return [dict(date=str(d),open=100+i,high=101+i,low=99+i,close=100+i,
                     adjusted_close=100+i,volume=1000) for i,d in enumerate(days) if d.weekday()<5]
    def fx(self,c,start,end):
        self.assertEqual(c,'EUR')
        return {start+timedelta(days=i):D(4) for i in range((end-start).days+1)}
    def test_complete_research_only(self):
        r=qualify(self.request,self.fx,NOW)
        self.assertEqual(r['state'],'aligned_data_available')
        self.assertEqual(r['available_count'],4)
        self.assertEqual(r['experimental_capital_pln'],'28260')
        self.assertFalse(r['real_trading'])
        self.assertFalse(r['independent_calendar_verified'])
        self.assertFalse(r['broker_ike_eligibility_verified'])
        self.assertEqual(r['references'][0]['fx_date'],'2026-12-01')
    def test_listing_mismatch(self):
        def wrong(path,p):
            data=self.request(path,p)
            if path=='exchange-symbol-list/XETRA':data[0]['Isin']='WRONG'
            return data
        r=qualify(wrong,self.fx,NOW)
        self.assertEqual(r['state'],'incomplete_data')
        self.assertEqual(r['available_count'],3)
        self.assertEqual(r['references'][0]['reason'],'provider_identity_unconfirmed')
    def test_missing_session_not_aligned(self):
        def missing(path,p):
            data=self.request(path,p)
            if path=='eod/VWCE.XETRA':data.pop(15)
            return data
        r=qualify(missing,self.fx,NOW)
        self.assertEqual(r['state'],'incomplete_data')
        self.assertEqual(r['available_count'],4)
        self.assertFalse(r['provider_dates_aligned'])
    def test_invalid_bars(self):
        def bad(path,p):
            data=self.request(path,p)
            if path=='eod/VWCE.XETRA':data[0]['volume']=0
            return data
        r=qualify(bad,self.fx,NOW)
        self.assertEqual(r['available_count'],3)
        self.assertEqual(r['references'][0]['reason'],'history_qualification_failed')

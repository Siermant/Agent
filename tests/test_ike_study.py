import unittest
from datetime import date,datetime,timedelta,timezone
from decimal import Decimal as D
from global_agent.ike_study import sessions,study,run,WEIGHTS
from global_agent.ucits_preflight import CATALOG

NOW=datetime(2026,12,3,12,tzinfo=timezone.utc)

class IKEStudyTests(unittest.TestCase):
    def test_calendar(self):
        ds=sessions(date(2026,8,5),date(2026,12,2))
        self.assertEqual(len(ds),86)
        self.assertEqual(sessions(date(2026,12,23),date(2027,1,4)),[date.fromisoformat(x) for x in ('2026-12-23','2026-12-28','2026-12-29','2026-12-30','2027-01-04')])
        with self.assertRaises(ValueError):sessions(date(2028,1,1),date(2028,2,1))
    def request(self,path,p):
        if path=='exchange-symbol-list/XETRA':
            return [dict(Code=s,Isin=x[0],Exchange='XETRA',Currency='EUR',Type='ETF') for s,x in CATALOG.items()]
        ds=sessions(date.fromisoformat(p['from']),date.fromisoformat(p['to']))
        return [dict(date=str(d),open=100+i,high=101+i,low=99+i,close=100+i,
                     adjusted_close=100+i,volume=1000) for i,d in enumerate(ds)]
    def fx(self,c,start,end):
        return {start+timedelta(days=i):D(4) for i in range((end-start).days+1)}
    def test_run(self):
        r=run(self.request,self.fx,NOW)
        self.assertEqual(r['sessions'],86)
        self.assertFalse(r['real_trading'])
        self.assertFalse(r['ledger_limits_changed'])
        self.assertTrue(r['local_only'])
        self.assertEqual(len(r['profiles']),5)
        for a in r['profiles']:
            self.assertEqual(a['actual_fills'],0)
            self.assertEqual(D(a['return_pct']),D(85)*sum(WEIGHTS[a['basket']].values()))
    def test_reject_common_missing_session(self):
        def missing(path,p):
            rows=self.request(path,p)
            if path.startswith('eod/'):rows.pop(20)
            return rows
        with self.assertRaises(ValueError):run(missing,self.fx,NOW)
    def test_drawdown(self):
        ds=sessions(date(2026,8,5),date(2026,12,2))
        v={s:{d:D(100 if i==0 else 50) for i,d in enumerate(ds)} for s in CATALOG}
        a=study(v,ds)
        self.assertEqual(D(a[0]['max_close_drawdown_pct']),D(20))
        self.assertEqual(D(a[-1]['max_close_drawdown_pct']),D(50))

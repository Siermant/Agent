import unittest
from datetime import datetime,date,time,timedelta,timezone
from decimal import Decimal as D
from uuid import UUID
from global_agent.alpaca_data import NY
from global_agent.etf_reference import reference,ETFS,parse_general

NOW=datetime(2026,12,3,12,tzinfo=timezone.utc)
END=date(2026,12,2)
START=END-timedelta(days=119)
ANCHOR=date(2026,11,27)
DAYS=[START+timedelta(days=i) for i in range(120) if (START+timedelta(days=i)).weekday()<5]

class ETFReferenceTests(unittest.TestCase):
    def general(self,start,end):
        return [dict(date=str(d),open='09:30',close='13:00' if d==ANCHOR else '16:00') for d in DAYS]
    def calendar(self,mic,start,end):
        return dict(market={'mic':mic},calendar=[
            dict(date=r['date'],core_start=datetime.combine(date.fromisoformat(r['date']),time.fromisoformat(r['open']),NY).isoformat(),
                 core_end=datetime.combine(date.fromisoformat(r['date']),time.fromisoformat(r['close']),NY).isoformat())
            for r in self.general(start,end)])
    def assets(self,s):
        return dict(symbol=s,id=str(UUID(int=list(ETFS).index(s)+1)),
                    exchange='ARCA' if s in ('SPY','VT') else 'NASDAQ',
                    status='active',**{'class':'us_equity'})
    def bars(self,params):
        self.assertEqual(params['feed'],'iex')
        self.assertEqual(params['currency'],'USD')
        s=params['symbols']
        return dict(bars={s:[dict(t=datetime.combine(d,time(),NY).isoformat(),
                                  o=100+i,h=101+i,l=99+i,c=100+i) for i,d in enumerate(DAYS)]},
                    next_page_token=None)
    def fx(self,c,start,end):
        self.assertEqual(c,'USD')
        return {start+timedelta(days=i):D(4) for i in range((end-start).days+1)}
    def run_reference(self,asset=None,calendar=None,bars=None):
        return reference(asset or self.assets,calendar or self.calendar,self.general,
                         bars or self.bars,self.fx,NOW,ANCHOR)
    def test_reference_not_position(self):
        r=self.run_reference()
        self.assertEqual(r['qualified_count'],4)
        self.assertEqual(r['anchor_close_utc'],'2026-11-27T18:00:00+00:00')
        self.assertTrue(r['arca_calendar_proxy'])
        self.assertFalse(r['total_return_verified'])
        self.assertFalse(r['eligible_for_orders'])
        self.assertFalse(r['ike_eligibility_verified'])
        self.assertFalse(r['simulated_position'])
        for x in r['references']:
            self.assertGreater(D(x['reference_value_pln']),D(50000))
            self.assertEqual(x['fx_date'],'2026-12-01')
    def test_calendar_disagreement(self):
        def wrong(mic,start,end):
            r=self.calendar(mic,start,end)
            r['calendar'].pop(1)
            return r
        with self.assertRaises(ValueError):self.run_reference(calendar=wrong)
    def test_missing_bars_and_venue_mismatch(self):
        def asset(s):
            r=self.assets(s)
            if s=='VT':r['exchange']='NYSE'
            return r
        def bars(p):
            r=self.bars(p)
            if p['symbols']=='SPY':r['bars']['SPY'].pop()
            return r
        r=self.run_reference(asset=asset,bars=bars)
        self.assertEqual(r['qualified_count'],2)
        by={x['ticker']:x for x in r['references']}
        self.assertEqual(by['VT']['reason'],'inactive_or_venue_mismatch')
        self.assertEqual(by['SPY']['reason'],'qualification_failed')
        self.assertNotIn('reference_value_pln',by['VT'])
        self.assertNotIn('reference_value_pln',by['SPY'])

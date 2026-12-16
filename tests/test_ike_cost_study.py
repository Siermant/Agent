import unittest
from datetime import date,datetime,timedelta,timezone
from decimal import Decimal as D
from global_agent.ike_cost_study import simulate,run,charge,load_series,COSTS
from global_agent.ike_emakler import MBANK_EMAKLER, PaperFunding
from global_agent.ike_study import sessions,CAPITAL
from global_agent.ucits_preflight import CATALOG

NOW=datetime(2026,12,3,12,tzinfo=timezone.utc)

class IKECostStudyTests(unittest.TestCase):
    def test_constant_price_cost_and_cash(self):
        ds=[date(2026,1,2),date(2026,1,5),date(2026,2,2)]
        data={'VWCE':{d:(D(500),D(500)) for d in ds}}
        a=simulate(data,ds,{'VWCE':D(1)},'hold','base')
        b=simulate(data,ds,{'VWCE':D(1)},'hold','stress')
        self.assertEqual(a['simulated_fills'],1)
        self.assertEqual(a['actual_fills'],0)
        self.assertGreaterEqual(D(a['cash_pln']),0)
        self.assertEqual(D(a['value_pln']),CAPITAL-D(a['modeled_cost_pln']))
        self.assertGreater(D(a['value_pln']),D(b['value_pln']))
        self.assertIsInstance(a['whole_units_held']['VWCE'],int)
        self.assertEqual(charge(1,D(500),'buy','base')[0]-D(500),charge(1,D(500),'buy','base')[1])
    def test_calendar_rebalance_and_reserve(self):
        ds=[date(2026,1,2),date(2026,1,30),date(2026,2,2)]
        data={'VWCE':{d:(D(500 if i==0 else 1000),)*2 for i,d in enumerate(ds)},
              'EUNA':{d:(D(100),D(100)) for d in ds}}
        w={'VWCE':D('.4'),'EUNA':D('.2')}
        hold=simulate(data,ds,w,'hold','base')
        monthly=simulate(data,ds,w,'monthly','base')
        quarter=simulate(data,ds,w,'quarterly','base')
        self.assertEqual(hold,quarter)
        self.assertEqual(monthly['rebalances'],1)
        self.assertLess(monthly['whole_units_held']['VWCE'],hold['whole_units_held']['VWCE'])
        self.assertGreater(monthly['simulated_fills'],hold['simulated_fills'])
        self.assertGreaterEqual(D(monthly['cash_pln']),0)
    def request(self,path,p):
        if path=='exchange-symbol-list/XETRA':
            return [dict(Code=s,Isin=x[0],Exchange='XETRA',Currency='EUR',Type='ETF') for s,x in CATALOG.items()]
        ds=sessions(date.fromisoformat(p['from']),date.fromisoformat(p['to']))
        return [dict(date=str(d),open=100+i,high=101+i,low=99+i,close=100+i,adjusted_close=100+i,volume=1000) for i,d in enumerate(ds)]
    def fx(self,c,start,end):
        return {start+timedelta(days=i):D(4) for i in range((end-start).days+1)}
    def test_all_scenarios_single_download(self):
        calls=[]
        def request(path,p):
            calls.append(path)
            return self.request(path,p)
        r=run(request,self.fx,NOW)
        self.assertEqual(len(calls),5)
        self.assertEqual(len(r['results']),60)
        self.assertFalse(r['real_trading'])
        self.assertFalse(r['ledger_limits_changed'])
        self.assertTrue(r['local_only'])
        self.assertTrue(all(x['actual_fills']==0 for x in r['results']))
        self.assertEqual({x['sessions'] for x in r['results'] if x['window']=='recent_120_calendar_days'},{86})
    def test_reject_adjustment_discontinuity(self):
        def request(path,p):
            data=self.request(path,p)
            if path=='eod/VWCE.XETRA':data[0]['adjusted_close']=50
            return data
        with self.assertRaisesRegex(ValueError,'corporate action'):
            load_series(request,self.fx,NOW)

    def test_mbank_scenario_reuses_prices_and_compares_at_equal_cash(self):
        calls = []

        def request(path, params):
            calls.append(path)
            return self.request(path, params)

        funding = PaperFunding(2027, D('32000'), D('1000'))
        report = run(request, self.fx, NOW, modes=('hold',), broker_profile=MBANK_EMAKLER,
                     funding=funding)
        self.assertEqual(len(calls), 5)
        self.assertEqual(len(report['results']), 30)
        self.assertEqual({row['initial_pln'] for row in report['results']}, {'32000'})
        self.assertEqual(report['paper_funding']['ike_contribution_room_pln'], '29099')
        self.assertEqual(report['broker_trade_assumptions']['VWCE']['fx_rate_per_side'], '0.001')
        self.assertFalse(report['real_trading'])
        basket = {row['cost_model']: row for row in report['results']
                  if (row['window'], row['basket']) == ('extended', 'R1')}
        self.assertEqual(basket['mbank_emakler']['actual_fills'], 0)
        self.assertLess(D(basket['mbank_emakler']['modeled_cost_pln']),
                        D(basket['base']['modeled_cost_pln']))

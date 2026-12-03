import unittest
from datetime import date,timedelta
from decimal import Decimal as D
from global_agent.backtest import run

def bars(symbols,price,n=26):
    return [(date(2026,1,1)+timedelta(days=i),
             {s:(D(price(s,i)),D(price(s,i))) for s in symbols}) for i in range(n)]

class CryptoRiskStudyTests(unittest.TestCase):
    def test_cash_peak_lock_is_reported_without_releasing_it(self):
        symbols=('BTC-EUR','ETH-EUR','SOL-EUR','XRP-EUR')
        data=bars(symbols,lambda s,i:100+i if i<=20 else 1)
        result=run(data,'crypto','BTC-EUR')
        d=result['risk_diagnostics']['A']
        self.assertTrue(d['terminal_cash_peak_block'])
        self.assertEqual(d['terminal_held_symbols'],0)
        self.assertGreater(d['close_cash_peak_block_days'],0)
        self.assertLessEqual(D(d['terminal_equity_pln']),D(d['terminal_risk_peak_pln'])*D('.90'))
        self.assertIsNotNone(d['first_cash_peak_block_day'])
        self.assertEqual(result['entry_gate'],'none')
    def test_gate_blocks_entries_not_benchmark(self):
        data=bars(('BTC-EUR','ETH-EUR'),lambda s,i:200-i if s=='BTC-EUR' else 100+i)
        baseline=run(data,'crypto','BTC-EUR')
        gated=run(data,'crypto','BTC-EUR',entry_gate='btc_trend')
        self.assertGreater(baseline['profiles']['A']['fills'],0)
        self.assertEqual(gated['profiles']['A']['fills'],0)
        self.assertGreater(gated['risk_diagnostics']['A']['entry_gate_skip_days'],0)
        self.assertEqual(gated['profiles']['E'],baseline['profiles']['E'])
    def test_gate_uses_only_prior_closes(self):
        data=bars(('BTC-EUR','ETH-EUR'),lambda s,i:100+i)
        a=run(data[:24],'crypto','BTC-EUR',entry_gate='btc_trend')
        data[25][1]['BTC-EUR']=(D(1),D(1))
        b=run(data,'crypto','BTC-EUR',entry_gate='btc_trend')
        for p in 'ABCDE':
            self.assertEqual(a['profiles'][p]['history'],b['profiles'][p]['history'][:4])
    def test_invalid_gate(self):
        with self.assertRaises(ValueError):
            run(bars(('BTC-EUR',),lambda s,i:100+i),'crypto','BTC-EUR',entry_gate='reset_peak')

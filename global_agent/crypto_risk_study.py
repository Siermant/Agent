"""Research-only continuous risk-lock diagnosis and prior BTC trend gate.
No production ledger, broker access, risk reset, or change in live settings.
"""
import argparse,json,tempfile
from pathlib import Path
from datetime import date,timedelta
from decimal import Decimal as D
from .history import download
from .backtest import load_csv,run,WARMUP
from .paper_live import ALL_UNIVERSE,UNIVERSE
from .crypto_cost_study import SPREADS

def study(bars):
    if len(bars)<=WARMUP or any(set(rows)!=set(ALL_UNIVERSE) for _,rows in bars):
        raise ValueError('Complete eight-pair aligned history required')
    if any(b[0]-a[0]!=timedelta(days=1) for a,b in zip(bars,bars[1:])):
        raise ValueError('Continuous UTC history required')
    core=[(d,{s:v for s,v in rows.items() if s in UNIVERSE}) for d,rows in bars]
    for name,data in [('CORE_2',core),('ALL_8',bars)]:
        for gate in ('none','btc_trend'):
            for factor in (D(1),D(2)):
                out=run(data,'crypto','BTC-EUR',entry_gate=gate,
                        spread_by_symbol={s:str(D(SPREADS[s])*factor) for s in data[0][1]})
                rows={}
                for p,a in out['profiles'].items():
                    row={k:v for k,v in a.items() if k!='history'}
                    row.update(out['risk_diagnostics'].get(p,{}))
                    rows[p]=row
                yield dict(universe=name,entry_gate=gate,spread_multiplier=str(factor),
                           first_test_day=data[WARMUP][0].isoformat(),last_day=data[-1][0].isoformat(),
                           test_days=len(data)-WARMUP,real_trading=False,risk_limits_changed=False,
                           assumptions=out['assumptions'],profiles=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',type=date.fromisoformat,default=date(2025,12,8))
    p.add_argument('--end',type=date.fromisoformat,default=date(2026,12,2))
    a=p.parse_args()
    with tempfile.TemporaryDirectory(prefix='gta-risk-study-') as tmp:
        path=Path(tmp)/'history.csv'
        n=download(a.start,a.end,ALL_UNIVERSE,path)
        print(json.dumps(dict(state='history_ready',rows=n,start=str(a.start),end=str(a.end),
                              real_trading=False,historical_spreads_verified=False,
                              research_only=True)),flush=True)
        for out in study(load_csv(path)):
            print(json.dumps(out,allow_nan=False),flush=True)

if __name__=='__main__':main()

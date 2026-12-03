"""Continuous historical paper research, no production state or credentials.
Per-pair spreads are scenario inputs rounded above three observed samples on
2026-12-03, not historical estimates or verified execution costs.
"""
import argparse
import json
import tempfile
from pathlib import Path
from datetime import date,datetime,timezone,timedelta
from decimal import Decimal as D
from .history import download
from .backtest import load_csv,run,WARMUP
from .paper_live import ALL_UNIVERSE,UNIVERSE

SPREADS={'BTC-EUR':'0.0003','ETH-EUR':'0.0003','XRP-EUR':'0.0012',
         'SOL-EUR':'0.0020','LINK-EUR':'0.0017','DOGE-EUR':'0.0020',
         'ADA-EUR':'0.0040','AVAX-EUR':'0.0051'}

def study(bars):
    if len(bars)<=WARMUP or any(set(rows)!=set(ALL_UNIVERSE) for _,rows in bars):
        raise ValueError('Complete eight-pair aligned history required')
    if any(b[0]-a[0]!=timedelta(days=1) for a,b in zip(bars,bars[1:])):
        raise ValueError('Continuous UTC history required')
    core=[(d,{s:v for s,v in rows.items() if s in UNIVERSE}) for d,rows in bars]
    for name,data in [('CORE_2',core),('ALL_8',bars)]:
        for model,factor in [('uniform_0.2pct',None),('observed_scenario',D(1)),('double_spread_stress',D(2))]:
            spreads=None if factor is None else {s:str(D(SPREADS[s])*factor) for s in data[0][1]}
            out=run(data,'crypto','BTC-EUR',spread='0.002',spread_by_symbol=spreads)
            yield {'universe':name,'cost_scenario':model,'real_trading':False,
                   'first_bar':data[0][0].isoformat(),'first_test_day':data[WARMUP][0].isoformat(),
                   'last_day':data[-1][0].isoformat(),'test_days':len(data)-WARMUP,
                   'assumptions':out['assumptions'],
                   'profiles':{p:{k:v for k,v in a.items() if k!='history'} for p,a in out['profiles'].items()}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',type=date.fromisoformat,default=date(2025,12,8))
    p.add_argument('--end',type=date.fromisoformat,default=date(2026,12,2))
    a=p.parse_args()
    with tempfile.TemporaryDirectory(prefix='gta-cost-study-') as tmp:
        path=Path(tmp)/'history.csv'
        n=download(a.start,a.end,ALL_UNIVERSE,path)
        print(json.dumps({'state':'history_ready','rows':n,'start':str(a.start),'end':str(a.end),
                          'real_trading':False,'historical_spreads_verified':False}),flush=True)
        for out in study(load_csv(path)):
            print(json.dumps(out,allow_nan=False),flush=True)

if __name__=='__main__':main()

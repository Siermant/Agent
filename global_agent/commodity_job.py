"""Scheduled commodity reference research; local values, remote health only."""
import json,os
from datetime import datetime,date,timedelta,timezone
from decimal import Decimal as D
from pathlib import Path
from urllib.error import HTTPError
from .commodity_reference import (qualify,asset_client,CATALOG,FLAGS,ANCHOR,NY,
    calendar_client,general_calendar_client,client,credentials,rates)
from .equity_data import moment
from .crypto_shadow import atomic_write

MAX_BYTES=32768
METRICS=('return_since_anchor_pln_pct','return_20_pln_pct','return_60_pln_pct')

def num(v,lo,hi):
    x=D(str(v))
    if not x.is_finite() or not D(lo)<=x<=D(hi):raise ValueError('Invalid metric')
    return str(x)

def validate(r,now):
    if any(r.get(k) is not v for k,v in FLAGS.items()):raise ValueError('Unsafe flags')
    checked=moment(r['checked_utc'])
    if not timedelta(0)<=now-checked<=timedelta(hours=36):raise ValueError('Stale report')
    out=dict(FLAGS,checked_utc=checked.isoformat())
    if r['state']=='failed':return dict(out,state='failed')
    constants=dict(state='commodity_reference_review',source='alpaca_iex_daily',
        fx_source='nbp_table_a_prior_day',calendar_basis='provider_US_v2_matches_XNAS_XNYS_v3',
        arca_calendar_proxy=True,anchor_session=ANCHOR.isoformat())
    if any(r.get(k)!=v for k,v in constants.items()):raise ValueError('Invalid source')
    last=date.fromisoformat(r['last_session'])
    if not 1<=(checked.astimezone(NY).date()-last).days<=7 or not 0<=(last-ANCHOR).days<=365:
        raise ValueError('Invalid date')
    n=r['sessions']
    if type(n) is not int or not 61<=n<=366:raise ValueError('Invalid sessions')
    rows=r['references']
    if not isinstance(rows,list) or len(rows)!=len(CATALOG):raise ValueError('Invalid references')
    clean=[];seen=set();qualified=0
    for a in rows:
        s=a['ticker']
        if s not in CATALOG or s in seen:raise ValueError('Invalid ticker')
        seen.add(s);commodity,structure=CATALOG[s]
        identity=dict(ticker=s,commodity=commodity,structure=structure,mic='ARCX',currency='USD')
        if any(a.get(k)!=v for k,v in identity.items()):raise ValueError('Invalid identity')
        row=dict(identity,state=a['state'])
        if a['state']=='unavailable':
            if a['reason'] not in ('qualification_failed','inactive_or_venue_mismatch'):
                raise ValueError('Invalid reason')
            row['reason']=a['reason']
        elif a['state']=='qualified_reference':
            fx=date.fromisoformat(a['fx_date'])
            if type(a['bars']) is not int or a['bars']!=n or not 0<(last-fx).days<=7:
                raise ValueError('Invalid bars or FX')
            row.update(bars=n,fx_date=fx.isoformat(),last_close_usd=num(a['last_close_usd'],'.000001',1000000),
                       max_close_drawdown_60_pct=num(a['max_close_drawdown_60_pct'],0,100))
            for k in METRICS:row[k]=num(a[k],-100,1000000)
            qualified+=1
        else:raise ValueError('Invalid state')
        clean.append(row)
    if type(r['qualified_count']) is not int or r['qualified_count']!=qualified:
        raise ValueError('Invalid qualified count')
    return dict(out,**constants,last_session=last.isoformat(),sessions=n,qualified_count=qualified,references=clean)

def refresh(root,fetch,clock=lambda:datetime.now(timezone.utc)):
    try:r=validate(fetch(),clock())
    except Exception as exc:
        r=dict(FLAGS,state='failed',checked_utc=clock().isoformat(),error_type=type(exc).__name__)
        if isinstance(exc,HTTPError):r['http_status']=exc.code
    raw=json.dumps(r,allow_nan=False).encode()
    if len(raw)>MAX_BYTES:raise ValueError('Oversized report')
    atomic_write(root,'commodity.json',raw,0o644)
    return r

def health(root,now):
    base=dict(FLAGS,generated_utc=now.isoformat(),market_values_local_only=True)
    try:
        with (Path(root)/'commodity.json').open('rb') as f:raw=f.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:raise ValueError('Oversized report')
        r=validate(json.loads(raw),now)
        if r['state']=='failed':return dict(base,state='failed',checked_utc=r['checked_utc'])
        return dict(base,state='ok' if r['qualified_count']==len(CATALOG) else 'partial',
                    checked_utc=r['checked_utc'],qualified_count=r['qualified_count'],
                    expected_count=len(CATALOG),
                    checks=[dict(ticker=a['ticker'],state=a['state']) for a in r['references']])
    except (OSError,ValueError,TypeError,KeyError,ArithmeticError,AttributeError):
        return dict(base,state='unavailable_or_stale')

def main():
    root=Path(os.environ['CACHE_DIRECTORY'])
    if root!=Path('/var/cache/gta-commodity-export'):raise SystemExit('Unexpected cache directory')
    def fetch():
        key,secret=credentials(os.environ['CREDENTIALS_DIRECTORY'])
        return qualify(asset_client(key,secret),calendar_client(key,secret),
                       general_calendar_client(key,secret),client(key,secret),rates,datetime.now(timezone.utc))
    r=refresh(root,fetch)
    print(json.dumps(health(root,datetime.now(timezone.utc))))
    if r.get('qualified_count')!=len(CATALOG):raise SystemExit(1)
if __name__=='__main__':main()

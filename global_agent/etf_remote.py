"""Publish bounded reference-only ETF summaries to the existing private diagnostics."""
import json,os
from datetime import datetime,date,timedelta,timezone
from decimal import Decimal as D
from pathlib import Path
from .etf_reference import ETFS,FLAGS
from .etf_job import ANCHOR
from .alpaca_data import NY
from .equity_data import moment
from .remote_diag import GitHubSink

def num(v,lo,hi):
    x=D(str(v))
    if not x.is_finite() or not D(lo)<=x<=D(hi):raise ValueError('Invalid reference number')
    return x

def summarize(root,now):
    base=dict(FLAGS,generated_utc=now.isoformat())
    try:
        with (Path(root)/'etf.json').open('rb') as f:raw=f.read(262145)
        if len(raw)>262144:raise ValueError('Oversized report')
        r=json.loads(raw)
        if any(r.get(k) is not v for k,v in FLAGS.items()):raise ValueError('Unsafe flags')
        checked=moment(r['checked_utc'])
        if not timedelta(0)<=now-checked<=timedelta(hours=36):
            return dict(base,state='stale',checked_utc=checked.isoformat())
        out=dict(base,checked_utc=checked.isoformat())
        if r['state']=='failed':return dict(out,state='failed')
        constants=dict(state='reference_review',source='alpaca_iex_daily',
                       fx_source='nbp_table_a_prior_day',calendar_basis='provider_US_v2_matches_XNAS_XNYS_v3',
                       arca_calendar_proxy=True,anchor_session=ANCHOR.isoformat(),
                       anchor_method='completed_close_not_execution')
        if any(r.get(k)!=v for k,v in constants.items()):raise ValueError('Unexpected reference policy')
        last=date.fromisoformat(r['last_session']);cl=moment(r['last_close_utc']);anchor_cl=moment(r['anchor_close_utc'])
        if (anchor_cl.astimezone(NY).date()!=ANCHOR or cl.astimezone(NY).date()!=last
            or not anchor_cl<=cl<=checked or not 1<=(checked.astimezone(NY).date()-last).days<=6
            or not 0<=(last-ANCHOR).days<=365):
            raise ValueError('Invalid reference chronology')
        n=r['sessions']
        if type(n) is not int or not 61<=n<=366:raise ValueError('Invalid session count')
        rows=r['references']
        if not isinstance(rows,list) or len(rows)!=4:raise ValueError('Expected four references')
        seen=set();clean=[];qualified=0
        for a in rows:
            ticker=a['ticker']
            if ticker not in ETFS or ticker in seen:raise ValueError('Unexpected ticker')
            seen.add(ticker)
            scope,mic,exchanges=ETFS[ticker]
            if a['scope']!=scope or a['expected_mic']!=mic:raise ValueError('Unexpected reference identity')
            row=dict(ticker=ticker,scope=scope,expected_mic=mic,state=a['state'])
            if a['state']=='unavailable':
                if a['reason'] not in ('qualification_failed','inactive_or_venue_mismatch'):
                    raise ValueError('Unexpected unavailable reason')
                row['reason']=a['reason'];clean.append(row);continue
            if a['state']!='qualified_reference' or a['reported_exchange'] not in exchanges or a['bars']!=n:
                raise ValueError('Invalid qualified reference')
            fx=date.fromisoformat(a['fx_date'])
            if not 0<(last-fx).days<=7:raise ValueError('Invalid prior FX')
            ret=num(a['adjusted_pln_return_pct'],-100,1000000)
            value=num(a['reference_value_pln'],0,1000000000)
            if value<=0 or abs(value-D(50000)*(1+ret/100))>D('.01'):
                raise ValueError('Reference value mismatch')
            row.update(reported_exchange=a['reported_exchange'],bars=n,fx_date=fx.isoformat(),
                       fx_pln_per_usd=str(num(a['fx_pln_per_usd'],'.000001',10000)),
                       raw_last_close_usd=str(num(a['raw_last_close_usd'],'.000001',1000000)),
                       adjusted_pln_return_pct=str(ret),reference_value_pln=str(value))
            for k in ('price_only_usd_return_pct','adjusted_pln_return_20_pct','adjusted_pln_return_60_pct'):
                row[k]=str(num(a[k],-100,1000000))
            qualified+=1;clean.append(row)
        if type(r['qualified_count']) is not int or r['qualified_count']!=qualified:
            raise ValueError('Qualification count mismatch')
        return dict(out,**constants,anchor_close_utc=anchor_cl.isoformat(),last_session=last.isoformat(),
                    last_close_utc=cl.isoformat(),sessions=n,qualified_count=qualified,references=clean)
    except (OSError,ValueError,TypeError,KeyError,ArithmeticError,AttributeError) as exc:
        return dict(base,state='unavailable',error_type=type(exc).__name__)

def publish(root,token_path,now=None,sink_factory=GitHubSink):
    from . import remote_diag
    report=summarize(root,now or datetime.now(timezone.utc))
    token=Path(token_path).read_text().strip()
    if not token:raise ValueError('Missing token')
    remote_diag.FILES['etf']='etf.json'
    try:sink_factory(token).send('etf',report)
    finally:remote_diag.FILES.pop('etf',None)
    return report

def main():
    try:
        token=Path(os.environ['CREDENTIALS_DIRECTORY'])/'github-token'
        r=publish('/run/gta-etf-report',token)
        print(json.dumps({k:v for k,v in r.items() if k!='references'},indent=2))
    except Exception as exc:
        print(json.dumps(dict(FLAGS,state='publish_failed',error_type=type(exc).__name__)))
        raise SystemExit(1)
if __name__=='__main__':main()

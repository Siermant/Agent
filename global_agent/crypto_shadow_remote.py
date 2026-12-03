"""Publish bounded, allowlisted shadow experiment reports; no ledger or broker access."""
import json
import os
from datetime import datetime,timezone,timedelta,date
from decimal import Decimal as D
from pathlib import Path
from .equity_data import moment
from .crypto_shadow import COHORTS,FLAGS
from .remote_diag import GitHubSink

def number(v,minimum=0,maximum=1000000000):
    x=D(str(v))
    if not x.is_finite() or not D(minimum)<=x<=D(maximum):
        raise ValueError('Invalid number')
    return x

def count(v):
    if type(v) is not int or not 0<=v<=1000000:
        raise ValueError('Invalid count')
    return v

def summarize(directory,now):
    base=dict(FLAGS,generated_utc=now.isoformat())
    try:
        with (Path(directory)/'shadow.json').open('rb') as f:raw=f.read(262145)
        if len(raw)>262144:raise ValueError('Oversized report')
        r=json.loads(raw)
        if any(r.get(k) is not v for k,v in FLAGS.items()):
            raise ValueError('Unexpected safety flags')
        checked=moment(r['checked_utc'])
        if not timedelta(0)<=now-checked<=timedelta(hours=8):
            return dict(base,state='stale',checked_utc=checked.isoformat())
        out=dict(base,checked_utc=checked.isoformat())
        if r['state']=='failed':return dict(out,state='failed')
        if type(r['schema']) is not int or r['schema']!=1:
            raise ValueError('Unexpected schema')
        started=moment(r['started_utc'])
        if started>checked:raise ValueError('Invalid start chronology')
        out.update(schema=1,started_utc=started.isoformat())
        if r['state']=='initialized' and r['cohorts']=={}:
            return dict(out,state='initialized')
        if r['state']!='shadow_review' or set(r['cohorts'])!=set(COHORTS):
            raise ValueError('Unexpected cohort state')
        fx=date.fromisoformat(r['fx_date'])
        if not 0<(checked.date()-fx).days<=7 or r['quote_source']!='OKX EEA' or type(r['btc_trend']) is not bool:
            raise ValueError('Invalid FX or trend')
        clean={}
        for name,(universe,gate) in COHORTS.items():
            c=r['cohorts'][name]
            if c['universe']!=list(universe) or c['entry_gate']!=gate or c['state'] not in ('ok','incomplete_inputs'):
                raise ValueError('Invalid cohort policy')
            missing=c['missing_symbols']
            if (not isinstance(missing,list) or len(missing)!=len(set(missing))
                or not set(missing)<=set(universe) or bool(missing)!=(c['state']=='incomplete_inputs')
                or (name!='expanded_btc_gate' and missing)):
                raise ValueError('Invalid missing symbols')
            if not isinstance(c['accounts'],list) or len(c['accounts'])!=5:
                raise ValueError('Expected five accounts per cohort')
            rows=[];seen=set()
            for a in c['accounts']:
                account=a['account']
                if account not in {p+':crypto' for p in 'ABCDE'} or account in seen:
                    raise ValueError('Unexpected account')
                seen.add(account)
                initial=number(a['initial_pln']);cash=number(a['cash_pln'])
                fills=count(a['fills']);skips=count(a['gate_skips'])
                if initial!=20000 or (gate=='none' and skips):
                    raise ValueError('Unexpected initial capital or gate skips')
                positions=a['positions']
                if not isinstance(positions,dict) or not set(positions)<=set(universe):
                    raise ValueError('Unexpected positions')
                qty={s:number(q) for s,q in positions.items()}
                if any(q<=0 or q%D('.000001')!=0 for q in qty.values()):
                    raise ValueError('Invalid quantity')
                benchmark=account.startswith('E:')
                if benchmark and (set(qty)-{'BTC-EUR'} or fills>1 or skips or (fills==1)!=bool(qty)):
                    raise ValueError('Unexpected benchmark')
                if fills<len(qty):raise ValueError('Position without fills')
                valued=a['valued_at']
                equity=a['last_equity_pln']
                if valued is None or equity is None:
                    if (valued is not None or equity is not None or c['state']=='ok'
                        or fills or qty or cash!=initial or skips):
                        raise ValueError('Missing valuation')
                    eq=initial
                else:
                    at=moment(valued)
                    if not started<=at<=checked or (c['state']=='ok' and at!=checked):
                        raise ValueError('Invalid valuation chronology')
                    valued=at.isoformat();eq=number(equity)
                ret=number(a['return_pct'],-100,10000000);dd=number(a['current_drawdown_pct'],0,100)
                if cash>eq or (not qty and eq!=cash) or abs(ret-(eq/initial-1)*100)>D('.000001'):
                    raise ValueError('Inconsistent equity')
                peak=a['peak_blocked'];locked=a['cash_peak_lock']
                if type(peak) is not bool or type(locked) is not bool or peak!=(not benchmark and dd>=10) or locked!=(peak and not qty):
                    raise ValueError('Inconsistent risk flags')
                rows.append(dict(account=account,initial_pln=str(initial),cash_pln=str(cash),
                    last_equity_pln=None if equity is None else str(eq),valued_at=valued,
                    positions={s:str(q) for s,q in sorted(qty.items())},fills=fills,return_pct=str(ret),
                    current_drawdown_pct=str(dd),peak_blocked=peak,cash_peak_lock=locked,gate_skips=skips))
            clean[name]=dict(state=c['state'],universe=list(universe),entry_gate=gate,
                             missing_symbols=missing,accounts=rows)
        return dict(out,state='shadow_review',fx_date=fx.isoformat(),quote_source='OKX EEA',
                    btc_trend=r['btc_trend'],cohorts=clean)
    except (OSError,ValueError,TypeError,KeyError,ArithmeticError,AttributeError) as exc:
        return dict(base,state='unavailable',error_type=type(exc).__name__)

def publish(directory,token_path,now=None,sink_factory=GitHubSink):
    from . import remote_diag
    report=summarize(directory,now or datetime.now(timezone.utc))
    token=Path(token_path).read_text().strip()
    if not token:raise ValueError('Missing token')
    remote_diag.FILES['shadow']='shadow.json'
    try:sink_factory(token).send('shadow',report)
    finally:remote_diag.FILES.pop('shadow',None)
    return report

def main():
    try:
        token=Path(os.environ['CREDENTIALS_DIRECTORY'])/'github-token'
        r=publish('/run/gta-shadow-report',token)
        print(json.dumps({k:v for k,v in r.items() if k!='cohorts'},indent=2))
    except Exception as exc:
        print(json.dumps(dict(FLAGS,state='publish_failed',error_type=type(exc).__name__)))
        raise SystemExit(1)
if __name__=='__main__':main()

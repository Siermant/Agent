"""Publish allowlisted, validated research-only Global rebalance snapshots.
Never sends orders, credentials, raw provider data or private ledgers.
"""
import json
import os
from datetime import datetime,timezone,timedelta
from decimal import Decimal as D
from pathlib import Path
from .equity_data import moment
from .equity_quotes import SYMBOLS,quote_delay
from .rebalance_preview import FLAGS
from .remote_diag import GitHubSink

ACCOUNTS={p+':global' for p in 'ABCDE'}
STATES={'cooldown','audit_stale','market_closed','quotes_unavailable',
        'session_changed','incomplete_quotes','failed','rebalance_preview'}
ROW_STATES={'proposal_only','no_change','cooldown','benchmark_waiting',
            'held_corporate_event_review','risk_history_stale','risk_blocked'}
REASONS={'noncash_event_review','unresolved_dividend','dividend_not_accounted',
         'new_or_revised_event','event_missing_from_current_feed','unresolved_event_history'}

def amount(v):
    x=D(str(v))
    if not x.is_finite() or not 0<=x<=100000000:
        raise ValueError('Invalid reference amount')
    return x

def blocks(raw):
    if not isinstance(raw,dict) or not set(raw)<=set(SYMBOLS):
        raise ValueError('Invalid corporate block symbols')
    out={}
    for s,reasons in raw.items():
        if not isinstance(reasons,list) or not reasons or not set(reasons)<=REASONS:
            raise ValueError('Unknown corporate review reason')
        out[s]=sorted(set(reasons))
    return out

def summarize(directory,now):
    base=dict(FLAGS,generated_utc=now.isoformat())
    try:
        with (Path(directory)/'rebalance.json').open('rb') as f:raw=f.read(262145)
        if len(raw)>262144:raise ValueError('Oversized report')
        r=json.loads(raw)
        if any(type(r.get(k)) is not type(v) or r[k]!=v for k,v in FLAGS.items()):
            raise ValueError('Unsafe flags')
        checked=moment(r['checked_utc'])
        if not timedelta(0)<=now-checked<=timedelta(hours=36):
            return dict(base,state='stale',checked_utc=checked.isoformat())
        state=r['state']
        if state not in STATES:raise ValueError('Unknown state')
        out=dict(base,state=state,checked_utc=checked.isoformat())
        if state=='failed':return out
        earliest=moment(r['earliest_review_utc'])
        source=r['quote_source'];delay=quote_delay(source)
        if type(r['quote_delay_seconds']) is not int or r['quote_delay_seconds']!=delay:
            raise ValueError('Incorrect quote delay')
        if (state=='cooldown')!=(checked<earliest):
            raise ValueError('Inconsistent cooldown')
        out.update(earliest_review_utc=earliest.isoformat(),quote_source=source,quote_delay_seconds=delay)
        if 'corporate_blocks' in r:out['corporate_blocks']=blocks(r['corporate_blocks'])
        if state!='rebalance_preview':return out
        audit=moment(r['audit_checked_utc'])
        start=moment(r['quote_observed_from_utc']);end=moment(r['quote_observed_to_utc'])
        if (not timedelta(0)<=checked-audit<=timedelta(hours=6)
            or not timedelta(seconds=delay)<=checked-end<=checked-start<=timedelta(seconds=delay+60)
            or r['retrospective_prices'] is not bool(delay)
            or r['cooldown_days']!=7 or r['turnover_limit_pct']!=15 or r['minimum_new_position_pct']!=1):
            raise ValueError('Invalid proposal chronology or policy')
        cb=out['corporate_blocks']
        if not isinstance(r['accounts'],list) or len(r['accounts'])!=5:
            raise ValueError('Expected five accounts')
        rows=[];seen=set()
        for a in r['accounts']:
            account=a['account'];state=a['state']
            if account not in ACCOUNTS or account in seen or state not in ROW_STATES:
                raise ValueError('Unexpected proposal account')
            if (account=='E:global')!=(state=='benchmark_waiting'):
                raise ValueError('Unexpected benchmark state')
            seen.add(account)
            eq=amount(a['equity_pln']);cost=amount(a['estimated_cost_pln']);turn=amount(a['turnover_pln'])
            if eq<=0 or cost>turn or turn>eq*D('.15'):
                raise ValueError('Proposal exceeds turnover limit')
            changes=a['proposed_changes']
            if not isinstance(changes,list) or len(changes)>52 or bool(changes)!=(state=='proposal_only'):
                raise ValueError('Inconsistent proposal')
            clean=[];symbols=set();fees=D(0);buy_seen=False
            for c in changes:
                t=c['ticker'];side=c['side'];qty=amount(c['quantity']);fee=amount(c['estimated_fee_pln'])
                if (t not in SYMBOLS or t in symbols or side not in ('buy','sell') or qty<1
                    or qty!=qty.to_integral_value() or fee<2 or (side=='sell' and buy_seen)
                    or (side=='buy' and t in cb)):
                    raise ValueError('Invalid proposed change')
                symbols.add(t);fees+=fee;buy_seen=buy_seen or side=='buy'
                clean.append(dict(ticker=t,side=side,quantity=str(qty),estimated_fee_pln=str(fee)))
            if fees>cost or (not changes and (cost!=0 or turn!=0)):
                raise ValueError('Inconsistent cost')
            row=dict(account=account,state=state,equity_pln=str(eq),estimated_cost_pln=str(cost),
                     turnover_pln=str(turn),proposed_changes=clean)
            if state in ('proposal_only','no_change'):
                cash=amount(a['projected_cash_pln']);projected=amount(a['projected_equity_pln'])
                if cash>projected or abs(eq-cost-projected)>D('.01'):
                    raise ValueError('Inconsistent projected valuation')
                row.update(projected_cash_pln=str(cash),projected_equity_pln=str(projected))
            if state=='held_corporate_event_review':
                b=blocks(a['held_corporate_blocks'])
                if not b or any(cb.get(k)!=v for k,v in b.items()):
                    raise ValueError('Inconsistent held block')
                row['held_corporate_blocks']=b
            rows.append(row)
        out.update(audit_checked_utc=audit.isoformat(),quote_observed_from_utc=start.isoformat(),
                   quote_observed_to_utc=end.isoformat(),retrospective_prices=bool(delay),
                   cooldown_days=7,turnover_limit_pct=15,minimum_new_position_pct=1,accounts=rows)
        return out
    except (OSError,ValueError,TypeError,KeyError,ArithmeticError,AttributeError):
        return dict(base,state='unavailable')

def publish(directory,token_path,now=None,sink_factory=GitHubSink):
    from . import remote_diag
    report=summarize(directory,now or datetime.now(timezone.utc))
    token=Path(token_path).read_text().strip()
    if not token:raise ValueError('Missing token')
    remote_diag.FILES['rebalance']='rebalance.json'
    try:sink_factory(token).send('rebalance',report)
    finally:remote_diag.FILES.pop('rebalance',None)
    return report

def main():
    try:
        token=Path(os.environ['CREDENTIALS_DIRECTORY'])/'github-token'
        r=publish('/var/cache/gta-rebalance-export',token)
        print(json.dumps({k:v for k,v in r.items() if k not in ('accounts','corporate_blocks')},indent=2))
    except Exception as exc:
        print(json.dumps(dict(FLAGS,state='publish_failed',error_type=type(exc).__name__)))
        raise SystemExit(1)
if __name__=='__main__':main()

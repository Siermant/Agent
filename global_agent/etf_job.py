"""Daily ETF reference refresh; separate from portfolios and GitHub credentials."""
import json,os
from datetime import datetime,date,timezone
from pathlib import Path
from .etf_reference import reference,FLAGS,general_calendar_client
from .equity_job import credentials
from .equity_expand import asset_client
from .equity_preflight import calendar_client
from .alpaca_data import client
from .fx_reference import rates
from .crypto_shadow import atomic_write

ANCHOR=date(2026,11,27)

def refresh(root,fetch,clock=lambda:datetime.now(timezone.utc)):
    try:
        r=fetch()
        if (any(r.get(k) is not v for k,v in FLAGS.items())
            or r.get('state')!='reference_review' or r.get('anchor_session')!=ANCHOR.isoformat()):
            raise ValueError('Unexpected ETF reference result')
    except Exception as exc:
        r=dict(FLAGS,state='failed',checked_utc=clock().isoformat(),error_type=type(exc).__name__)
    raw=json.dumps(r,allow_nan=False).encode()
    if len(raw)>262144:raise ValueError('Oversized report')
    atomic_write(root,'etf.json',raw,0o644)
    return r

def main():
    root=Path(os.environ['CACHE_DIRECTORY'])
    if root!=Path('/var/cache/gta-etf-export'):
        raise SystemExit('Unexpected cache directory')
    def fetch():
        key,secret=credentials(os.environ['CREDENTIALS_DIRECTORY'])
        return reference(asset_client(key,secret),calendar_client(key,secret),
                         general_calendar_client(key,secret),client(key,secret),rates,
                         datetime.now(timezone.utc),ANCHOR)
    r=refresh(root,fetch)
    print(json.dumps({k:v for k,v in r.items() if k!='references'},indent=2))
    if r['state']=='failed':raise SystemExit(1)
if __name__=='__main__':main()

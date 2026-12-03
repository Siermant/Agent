"""Daily local historical IKE research, no portfolio or remote publication access."""
import json,os
from datetime import datetime,timezone
from pathlib import Path
from urllib.error import HTTPError
from .ike_cost_study import run,ALL_MODELS,FLAGS
from .ucits_preflight import client
from .crypto_shadow import atomic_write

def refresh(root,fetch,clock=lambda:datetime.now(timezone.utc),*,export_dir=None):
    try:
        r=fetch()
        if (any(r.get(k) is not v for k,v in FLAGS.items()) or r.get('state')!='ike_cost_study'
            or r.get('rebalance_modes')!=list(ALL_MODELS) or len(r.get('results',[]))!=80):
            raise ValueError('Unexpected research result')
    except Exception as exc:
        r=dict(FLAGS,state='failed',checked_utc=clock().isoformat(),error_type=type(exc).__name__)
        if isinstance(exc,HTTPError):r['http_status']=exc.code
    raw=json.dumps(r,allow_nan=False).encode()
    if len(raw)>262144:raise ValueError('Oversized report')
    atomic_write(root,'ike.json',raw,0o600)
    if export_dir is not None:
        atomic_write(export_dir,'ike.json',raw,0o644)
    return r

def main():
    root=Path(os.environ['STATE_DIRECTORY'])
    if root!=Path('/var/lib/gta-ike-research'):raise SystemExit('Unexpected state directory')
    def fetch():
        path=Path(os.environ['CREDENTIALS_DIRECTORY'])/'eodhd-token'
        with path.open(encoding='ascii') as f:token=f.read(257).strip()
        return run(client(token),modes=ALL_MODELS)
    export=Path(os.environ['CACHE_DIRECTORY'])
    if export!=Path('/var/cache/gta-ike-panel-export'):raise SystemExit('Unexpected cache directory')
    r=refresh(root,fetch,export_dir=export)
    # Journal exposes status only, not market data, portfolio results or token.
    status={k:r[k] for k in ('state','checked_utc','error_type','http_status') if k in r}
    status.update(real_trading=False,local_only=True,scenarios=len(r.get('results',[])))
    print(json.dumps(status))
    if r['state']=='failed':raise SystemExit(1)
if __name__=='__main__':main()

"""Publish only commodity qualification health, never market values or returns."""
import json,os
from datetime import datetime,timezone
from pathlib import Path
from .commodity_job import health
from . import remote_diag

def publish(root,token_path,now=None,sink_factory=remote_diag.GitHubSink):
    r=health(root,now or datetime.now(timezone.utc))
    token=Path(token_path).read_text().strip()
    if not token:raise ValueError('Missing token')
    remote_diag.FILES['commodity_health']='commodity-health.json'
    try:sink_factory(token).send('commodity_health',r)
    finally:remote_diag.FILES.pop('commodity_health',None)
    return r

def main():
    try:
        r=publish('/run/gta-commodity-report',Path(os.environ['CREDENTIALS_DIRECTORY'])/'github-token')
        print(json.dumps(r))
    except Exception as exc:
        print(json.dumps(dict(state='publish_failed',error_type=type(exc).__name__,real_trading=False)))
        raise SystemExit(1)
if __name__=='__main__':main()

"""Image-only diagnostic update for the existing four-overlay Global installation.
Preserves both ledgers and all Compose files. No trading or systemd changes.
"""
import argparse
import fcntl
import json
import os
import time
from datetime import datetime,timezone
from pathlib import Path
from ops.update_release import ROOT,BASE,TAG,command,backup_file,image_id
from ops.stage_release import REPO,SAFE,qualify
from ops.migrate_global_panel import NEW,FILES,UP,running,actual_reports
from ops.migrate_equity_panel import replace_text

CANDIDATE='883649ec202a8b35b1ce51623992c249c332d6a8'
VERSION='0.15.0-dev'
ALL_FILES=(*FILES,'compose.global.yaml')

def verify_config():
    expected=':'.join(ALL_FILES)
    lines=(ROOT/'.env').read_text().splitlines()
    values=[l.split('=',1)[1].strip() for l in lines if l.strip().startswith('COMPOSE_FILE=')]
    if values!=[expected] or os.environ.get('COMPOSE_FILE',expected)!=expected:
        raise ValueError('Expected exactly four existing Compose overlays')
    command(['git','fetch','--depth=1','--no-tags',REPO,CANDIDATE])
    if command(['git','rev-parse','FETCH_HEAD'],capture=True)!=CANDIDATE:
        raise ValueError('Unexpected commit')
    for name in ALL_FILES:
        p=ROOT/name
        if p.is_symlink() or command(['git','show',CANDIDATE+':'+name],capture=True)!=p.read_text().strip():
            raise ValueError('Compose file differs from approved candidate: '+name)
    command(NEW+['config','--quiet'])

def verify_diagnostics(image,minimum):
    # No credential, no private ledger, no network. Exercise the exact image's
    # diagnostics serialization using only the two real validated report mounts.
    probe=('from global_agent.remote_diag import snapshots; '
           'from datetime import datetime,timezone; '
           's={"version":"0.15.0-dev","mode":"monitor-only","paper":{"enabled":False,"state":"disabled"},"market":{"healthy":False,"checked":None},"statistics":[]}; '
           'a=snapshots(s,[],datetime.now(timezone.utc)); '
           'assert a["status"][1]["diagnostics_schema"]==2; '
           'assert a["status"][1]["global_paper"]["fills_count"]=='+str(int(minimum))+'; '
           'assert a["status"][1]["equity_research"]["instruments"]==28; '
           'assert len(a["hourly"][1]["global_paper"]["accounts"])==5; '
           'assert len(a["daily"][1]["global_paper"]["fills"])=='+str(int(minimum))+'; '
           'assert a["hourly"][1]["global_paper"]["quote_delay_seconds"]==900')
    command(['docker','run','--rm',*SAFE,
             '-e','GTA_GLOBAL_REPORT_DIR=/global-report','-e','GTA_EQUITY_REPORT_DIR=/equity-report',
             '--mount','type=bind,src=/var/cache/gta-global-export,dst=/global-report,readonly',
             '--mount','type=bind,src=/var/cache/gta-equity-export,dst=/equity-report,readonly',
             image,'python','-c',probe])

def fills(s):
    return sum(a['fills'] for a in s['global_paper']['accounts'])

def activate(candidate,old,before,archive,tag,recovery):
    minimum=sum(a['fills'] for a in before['accounts'])
    global_fills=fills(before)
    command(['docker','tag',old,tag])
    replace_text(recovery,json.dumps({'old_image':old,'rollback_tag':tag,
                                    'candidate':candidate,'backup':str(archive),
                                    'compose_files':ALL_FILES},indent=2),0o600)
    try:
        command(NEW+['stop','-t','60','agent'],timeout=90)
        backup_file(archive,old)
        command(['docker','tag',candidate,TAG])
        command(NEW+UP,timeout=120)
        for i in range(30):
            try:
                actual,after=running(NEW,VERSION,minimum)
                if actual!=candidate or fills(after)!=global_fills:
                    raise RuntimeError('Image or Global fills mismatch')
                break
            except Exception:
                if i==29:raise
                time.sleep(3)
    except Exception:
        try:
            command(NEW+['stop','-t','60','agent'],timeout=90)
            command(['docker','tag',old,TAG])
            command(NEW+UP,timeout=120)
            actual,after=running(NEW,VERSION,minimum)
            if actual!=old or fills(after)!=global_fills:
                raise RuntimeError('Rollback verification failed')
        except Exception as exc:
            raise RuntimeError('Rollback incomplete; use recovery manifest '+str(recovery)) from exc
        raise RuntimeError('Update failed; previous image restored: '+str(recovery))
    return {'activated':True,'version':VERSION,'diagnostics_schema':2,
            'commit':CANDIDATE,'image':candidate,'global_fills':global_fills,
            'backup':str(archive),'recovery':str(recovery)}

def update():
    verify_config()
    for timer in ('gta-global-mark.timer','gta-equity-research.timer','gta-corporate-audit.timer'):
        command(['systemctl','is-active',timer],capture=True)
    old,before=running(NEW,VERSION)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    previous=os.umask(0o022)
    try:
        candidate=image_id(qualify(CANDIDATE,BASE/('diagnostics-qualification-'+stamp+'.json'))['image_id'])
    finally:
        os.umask(previous)
    actual_reports(candidate)
    verify_diagnostics(candidate,fills(before))
    if candidate==old:
        return {'activated':False,'state':'already_running','image':old}
    command(['docker','run','--rm','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges','--memory','768m','--cpus','1',candidate,'python','-m','global_agent.preflight'],timeout=180)
    latest,before=running(NEW,VERSION)
    if latest!=old:
        raise RuntimeError('Running image changed during qualification')
    return activate(candidate,old,before,BASE/('before-diagnostics-'+stamp+'.tar.gz'),
                    'gta-rollback:diagnostics-'+stamp,BASE/('diagnostics-recovery-'+stamp+'.json'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply',action='store_true',required=True)
    p.parse_args()
    if os.geteuid()!=0 or Path.cwd().resolve()!=ROOT:
        p.error('Run as root from live repository')
    os.umask(0o077)
    BASE.mkdir(mode=0o700,exist_ok=True)
    with (BASE/'.update.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(json.dumps(update(),indent=2))
if __name__=='__main__':
    main()

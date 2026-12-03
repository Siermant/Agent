import json
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from global_agent.remote_diag import GitHubSink, Outbox, snapshots, run_cycle, TARGET

NOW=datetime(2026,11,26,12,tzinfo=timezone.utc)
STATE={'version':'test','mode':'monitor-only','paper':{'enabled':False,'state':'disabled'},'market':{'healthy':False,'checked':None,'secret':'SECRET'},'statistics':[],'secret':'SECRET'}

class MockSink:
    def __init__(self): self.sent=[]; self.fail=False
    def send(self,k,p):
        if self.fail: raise OSError('offline')
        self.sent.append((k,p))

class RemoteTests(unittest.TestCase):
    def test_public_blocked_before_write(self):
        sink=GitHubSink('test')
        calls=[]
        def request(method,path,payload=None):
            calls.append(method)
            return {'full_name':TARGET,'private':False,'visibility':'public','fork':False}
        sink.request=request
        with self.assertRaises(PermissionError): sink.send('status',{})
        self.assertEqual(calls,['GET'])
    def test_private_update(self):
        sink=GitHubSink('test'); calls=[]
        def request(method,path,payload=None):
            calls.append((method,path,payload))
            if path=='': return {'full_name':TARGET,'private':True,'visibility':'private','fork':False,'default_branch':'main'}
            if method=='GET': return {'type':'file','sha':'a'*40}
            return {}
        sink.request=request
        sink.send('status',{'real_trading':False})
        self.assertEqual(calls[-1][0:2],('PUT','/contents/status.json'))
        self.assertEqual(calls[-1][2]['sha'],'a'*40)
    def test_restart_and_outage(self):
        with tempfile.TemporaryDirectory() as t:
            sink=MockSink(); sink.fail=True
            with self.assertRaises(OSError): run_cycle(Outbox(t),sink,STATE,[],NOW)
            self.assertEqual(len(list(Path(t).glob('*.json'))),3)
            sink.fail=False
            run_cycle(Outbox(t),sink,STATE,[],NOW+timedelta(minutes=16))
            self.assertEqual(len(sink.sent),3)
            run_cycle(Outbox(t),sink,STATE,[],NOW+timedelta(minutes=17))
            self.assertEqual(len(sink.sent),3)
            run_cycle(Outbox(t),sink,STATE,[],NOW+timedelta(hours=1))
            self.assertEqual(len(sink.sent),5)
    def test_health_change_and_allowlist(self):
        a=snapshots(STATE,[],NOW)
        b=snapshots(dict(STATE,market={'healthy':True,'checked':None}),[],NOW)
        self.assertNotEqual(a['status'][0],b['status'][0])
        self.assertNotIn('SECRET',json.dumps(a))
        self.assertFalse(a['status'][1]['real_trading'])

    def test_validated_global_and_equity_reports(self):
        from unittest.mock import patch
        from global_agent.global_paper_initial import open_initial
        from global_agent.global_paper_mark import mark
        from global_agent.global_panel import export_panel
        from test_delayed_global import delayed, plan, NOW as OPEN
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            equity=root/'equity';equity.mkdir()
            g=root/'global';g.mkdir()
            open_initial(g,plan(),delayed(),lambda:OPEN)
            at=OPEN+timedelta(minutes=5)
            def fetch(symbols):
                s=delayed(at)
                s['quotes']={k:s['quotes'][k] for k in symbols}
                return s
            v=mark(g,fetch,lambda:at)
            export_panel(g,v,v)
            f={'research_only':True,'real_trading':False,'eligible_for_orders':False}
            row=dict(instrument_id='test',mic='XNAS',ticker='WMT',rank=1,
                     return_20_pct=1,return_60_pct=2,annualized_volatility_pct=3,max_drawdown_60_pct=4,score=5)
            report={'status':dict(f,state='ok',finished_utc=at.isoformat(),ranking_generated_utc=at.isoformat(),instruments=1,cohorts=1),
                    'ranking':dict(f,state='ranked',generated_utc=at.isoformat(),expected_instruments=1,
                                   cohorts=[dict(mic='XNAS',source='alpaca_iex_daily',last_session='2026-11-25',instruments=[row])])}
            report['secret']='NEVER_EXPORT'
            (equity/'panel.json').write_text(json.dumps(report))
            with patch.dict('os.environ',{'GTA_GLOBAL_REPORT_DIR':str(g),'GTA_EQUITY_REPORT_DIR':str(equity)}):
                out=snapshots(STATE,[],at)
                self.assertEqual(out['status'][1]['global_paper']['fills_count'],4)
                self.assertEqual(out['status'][1]['global_paper']['quote_delay_seconds'],900)
                self.assertEqual(out['status'][1]['equity_research']['instruments'],1)
                for key in ('hourly','daily'):
                    p=out[key][1]
                    self.assertEqual(p['diagnostics_schema'],2)
                    self.assertEqual(p['portfolio_scope'],'core_crypto_and_placeholders')
                    self.assertEqual(len(p['global_paper']['accounts']),5)
                    self.assertEqual(len(p['global_paper']['fills']),4)
                    self.assertEqual(p['equity_research']['cohorts'][0]['instruments'][0]['ticker'],'WMT')
                self.assertNotIn('NEVER_EXPORT',json.dumps(out))
                (g/'global.json').write_text('invalid')
                bad=snapshots(STATE,[],at)
                self.assertEqual(bad['hourly'][1]['global_paper']['state'],'unavailable')
                self.assertNotIn('accounts',bad['hourly'][1]['global_paper'])

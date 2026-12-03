import json,socket,tempfile,threading,unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch
import test_ike_cost_study as fixtures
from global_agent.ike_cost_study import run,ALL_MODELS
from global_agent.ike_job import refresh
from global_agent.ike_panel import read_report,render,UnixHTTPServer,Handler

class IKEPanelTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        self.root=Path(t.name);self.export=self.root/'cache';self.export.mkdir()
        f=fixtures.IKECostStudyTests()
        self.report=refresh(self.root,lambda:run(f.request,f.fx,fixtures.NOW,modes=ALL_MODELS),export_dir=self.export)
        self.path=self.export/'ike.json'
    def read(self):
        return read_report(self.path,fixtures.NOW)
    def test_validated_panel_and_export(self):
        self.assertEqual(self.path.stat().st_mode&0o777,0o644)
        self.assertEqual((self.root/'ike.json').stat().st_mode&0o777,0o600)
        self.assertEqual(len(self.read()[2]),80)
        for w in ('extended','recent_120_calendar_days'):
            for c in ('base','stress'):
                h=render(self.read(),w,c).decode()
                self.assertIn('Próg 5 p.p.',h)
                self.assertIn('Szczegóły 20 scenariuszy',h)
        self.report['secret']='NEVER_RENDER'
        self.path.write_text(json.dumps(self.report))
        self.assertNotIn(b'NEVER_RENDER',render(self.read()))
    def test_reject_stale_tampered_duplicate(self):
        with self.assertRaises(ValueError):read_report(self.path,fixtures.NOW+timedelta(days=2))
        self.report['results'][0]['cash_pln']='999999'
        self.path.write_text(json.dumps(self.report))
        with self.assertRaises(ValueError):self.read()
        self.report['results'][0]=self.report['results'][1]
        self.path.write_text(json.dumps(self.report))
        with self.assertRaises(ValueError):self.read()
    def test_unix_http_read_only_and_host(self):
        path=str(self.root/'http.sock')
        with UnixHTTPServer(path,Handler) as server:
            server.report_path=self.path
            valid=self.read()
            def request(raw):
                t=threading.Thread(target=server.handle_request,daemon=True);t.start()
                with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
                    s.settimeout(3);s.connect(path);s.sendall(raw)
                    pieces=[]
                    while chunk:=s.recv(65536):pieces.append(chunk)
                t.join(3)
                return b''.join(pieces)
            with patch('global_agent.ike_panel.read_report',return_value=valid):
                ok=request(b'GET /?window=extended&cost=base HTTP/1.0\r\nHost: localhost:8086\r\n\r\n')
                self.assertIn(b'200 OK',ok)
                self.assertIn(b'Cache-Control: no-store',ok)
                self.assertIn(b'Content-Security-Policy:',ok)
                self.assertIn(b'403 Forbidden',request(b'GET / HTTP/1.0\r\nHost: other.example\r\n\r\n'))
                self.assertIn(b'400 Bad Request',request(b'GET /?cost=bad HTTP/1.0\r\nHost: localhost:8086\r\n\r\n'))
                self.assertIn(b'501',request(b'POST / HTTP/1.0\r\nHost: localhost:8086\r\n\r\n'))

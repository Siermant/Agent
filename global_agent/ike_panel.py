"""Private, read-only IKE research panel, served only on a systemd UNIX socket."""
import html,json,os,socket
from datetime import datetime,date,timedelta,timezone
from decimal import Decimal as D
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
from urllib.parse import urlsplit,parse_qs
from .ike_cost_study import FLAGS,ALL_MODELS,COSTS
from .ike_study import WEIGHTS,CAPITAL,sessions
from .equity_data import moment

WINDOWS={'extended':'Dłuższy okres','recent_120_calendar_days':'120 dni kalendarzowych'}
MODES={'hold':'Kup i trzymaj','monthly':'Miesięcznie','quarterly':'Kwartalnie','threshold_5pp':'Próg 5 p.p.'}
BASKETS={'R1':'Defensywny','R2':'Umiarkowany','R3':'Rozwinięte + wschodzące','R4':'Globalny mieszany','R5':'Benchmark VWCE'}
COST_LABELS={'base':'Podstawowe','stress':'Podwojone'}
MAX_BYTES=262144

def number(v,lo=0,hi=1000000000):
    x=D(str(v))
    if not x.is_finite() or not D(lo)<=x<=D(hi):raise ValueError('Invalid number')
    return x

def count(v,hi=100000):
    if type(v) is not int or not 0<=v<=hi:raise ValueError('Invalid count')
    return v

def read_report(path,now):
    with Path(path).open('rb') as f:raw=f.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES:raise ValueError('Oversized report')
    r=json.loads(raw)
    if any(r.get(k) is not v for k,v in FLAGS.items()):raise ValueError('Unsafe flags')
    checked=moment(r['checked_utc'])
    if not timedelta(0)<=now-checked<=timedelta(hours=36):raise ValueError('Stale report')
    if r['state']!='ike_cost_study' or r['rebalance_modes']!=list(ALL_MODELS):
        raise ValueError('Research unavailable')
    expected={(w,b,m,c) for w in WINDOWS for b in WEIGHTS for m in ALL_MODELS for c in COSTS}
    rows=r['results']
    if not isinstance(rows,list) or len(rows)!=len(expected):raise ValueError('Incomplete study')
    data={};periods={}
    for a in rows:
        key=tuple(a[k] for k in ('window','basket','rebalance','cost_model'))
        if key not in expected or key in data:raise ValueError('Unexpected scenario')
        w,b,m,c=key
        first,last=(date.fromisoformat(a[k]) for k in ('first_session','last_session'))
        if not first<=last<checked.date() or (checked.date()-last).days>7:
            raise ValueError('Unexpected dates')
        n=count(a['sessions'],366)
        if n<61 or n!=len(sessions(first,last)):raise ValueError('Invalid session count')
        period=(first,last,n)
        if periods.setdefault(w,period)!=period:raise ValueError('Mixed periods')
        initial=number(a['initial_pln']);value=number(a['value_pln']);cash=number(a['cash_pln'])
        ret=number(a['return_pct'],-100,10000000);dd=number(a['max_close_drawdown_pct'],0,100)
        cost=number(a['modeled_cost_pln']);turnover=number(a['gross_turnover_pln'])
        fills=count(a['simulated_fills']);rebalances=count(a['rebalances'])
        if initial!=CAPITAL or value<=0 or cash>value or abs(ret-(value/initial-1)*100)>D('.000001'):
            raise ValueError('Inconsistent value')
        if type(a['actual_fills']) is not int or a['actual_fills']!=0 or rebalances>fills or cost>turnover:
            raise ValueError('Inconsistent simulated fills')
        units=a['whole_units_held']
        if not isinstance(units,dict) or set(units)!=set(WEIGHTS[b]):raise ValueError('Unexpected positions')
        units={s:count(q,100000000) for s,q in units.items()}
        data[key]=dict(value=value,cash=cash,ret=ret,dd=dd,cost=cost,fills=fills,rebalances=rebalances,units=units)
    if set(data)!=expected or periods['extended'][1]!=periods['recent_120_calendar_days'][1]:
        raise ValueError('Incomplete aligned study')
    return checked,periods,data

def esc(x):return html.escape(str(x),quote=True)
def fmt(x):return f'{x:,.2f}'.replace(',',' ').replace('.',',')
STYLE="""body{font:15px system-ui,sans-serif;background:#f4f6f9;color:#1b2635;margin:0}main{max-width:1180px;margin:auto;padding:24px}h1{font-size:26px;margin:0 0 8px}h2{font-size:18px}p{line-height:1.55}.sub{color:#536273}.notice{border-left:4px solid #ac7824;padding:12px;background:#fff7e7}form{display:flex;flex-wrap:wrap;gap:12px;align-items:end;margin:20px 0}label{display:grid;gap:4px}select,button{font:inherit;padding:9px;border:1px solid #aeb8c5;border-radius:6px;background:white}button{background:#234e77;color:white}.scroll{overflow:auto;background:white;border:1px solid #dce1e8;border-radius:8px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{text-align:right;padding:10px 12px;border-bottom:1px solid #e6e9ee}th:first-child,td:first-child{text-align:left}th{background:#e8eef5}small{color:#536273}.pos{color:#17643e}.neg{color:#a52a2a}a{color:#234e77}footer{margin-top:24px;color:#536273;font-size:13px}@media(max-width:600px){main{padding:14px}h1{font-size:22px}}"""
def page(content):
    return ('<!doctype html><html lang="pl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>GTA | Badania IKE</title><style>'+STYLE+'</style></head><body><main>'+content+'</main></body></html>').encode('utf-8')
def select(name,label,options,selected):
    opts=''.join('<option value="'+esc(k)+'"'+(' selected' if k==selected else '')+'>'+esc(v)+'</option>' for k,v in options.items())
    return '<label>'+esc(label)+'<select name="'+name+'">'+opts+'</select></label>'
def render(report,window='extended',cost='base'):
    if window not in WINDOWS or cost not in COSTS:raise ValueError('Invalid filter')
    checked,periods,data=report
    first,last,n=periods[window]
    h='<h1>Global Trading Agent | IKE</h1><p class="sub">Badania historyczne • '+esc(first)+' – '+esc(last)+' • '+str(n)+' sesji • aktualizacja '+esc(checked.isoformat())+'</p>'
    h+='<p class="notice">Wyłącznie symulacje historyczne. Brak rzeczywistych zleceń i niezależnej weryfikacji cen wykonania. Wyniki nie są prognozą.</p>'
    h+='<form method="get" action="/">'+select('window','Okres',WINDOWS,window)+select('cost','Koszty',COST_LABELS,cost)+'<button type="submit">Pokaż</button></form>'
    h+='<h2>Porównanie stóp zwrotu (%)</h2><div class="scroll"><table><thead><tr><th>Portfel</th>'+''.join('<th>'+esc(MODES[m])+'</th>' for m in ALL_MODELS)+'</tr></thead><tbody>'
    for b in WEIGHTS:
        h+='<tr><td>'+esc(b+' — '+BASKETS[b])+'</td>'
        for m in ALL_MODELS:
            v=data[window,b,m,cost]['ret'];h+='<td class="'+('pos' if v>=0 else 'neg')+'">'+fmt(v)+'%</td>'
        h+='</tr>'
    h+='</tbody></table></div><h2>Szczegóły 20 scenariuszy</h2><div class="scroll"><table><thead><tr><th>Portfel / metoda</th><th>Wartość (PLN)</th><th>Gotówka (PLN)</th><th>Obsunięcie</th><th>Koszty (PLN)</th><th>Transakcje</th><th>Rebalancing</th><th>Jednostki</th></tr></thead><tbody>'
    for b in WEIGHTS:
        for m in ALL_MODELS:
            a=data[window,b,m,cost]
            h+='<tr><td>'+esc(b+' / '+MODES[m])+'</td>'+''.join('<td>'+fmt(a[k])+('</td>' if k!='dd' else '%</td>') for k in ('value','cash','dd','cost'))+'<td>'+str(a['fills'])+'</td><td>'+str(a['rebalances'])+'</td><td>'+esc(', '.join(s+': '+str(q) for s,q in sorted(a['units'].items())))+'</td></tr>'
    h+='</tbody></table></div><footer>Kapitał 28 260 PLN na wariant. Dane EODHD / NBP, wyłącznie do użytku lokalnego. Brak podatków, odsetek i rzeczywistych taryf brokera. Okresy nakładają się. Wyceny nie uwzględniają kosztu hipotetycznej likwidacji końcowej.</footer>'
    return page(h)

class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(5)
        super().setup()
    def log_message(self,*args):pass
    def do_GET(self):
        if self.headers.get('Host') not in ('localhost:8086','127.0.0.1:8086','localhost','127.0.0.1'):
            self.reply(403,page('<h1>Dostęp lokalny</h1>'));return
        try:
            u=urlsplit(self.path)
            if u.path!='/' or u.scheme or u.netloc: self.reply(404,page('<h1>Nie znaleziono</h1>'));return
            q=parse_qs(u.query,max_num_fields=2,strict_parsing=True)
            if not set(q)<= {'window','cost'} or any(len(v)!=1 for v in q.values()):raise ValueError('Invalid query')
            window=q.get('window',['extended'])[0];cost=q.get('cost',['base'])[0]
            if window not in WINDOWS or cost not in COSTS:raise ValueError('Invalid filter')
        except ValueError:
            self.reply(400,page('<h1>Nieprawidłowy filtr</h1>'));return
        try:
            report=read_report(self.server.report_path,datetime.now(timezone.utc))
            body=render(report,window,cost)
        except (OSError,ValueError,TypeError,KeyError,ArithmeticError,AttributeError):
            self.reply(503,page('<h1>Raport IKE niedostępny</h1><p>Brak aktualnego, poprawnego wyniku badania. Sprawdź usługę gta-ike-research.</p>'));return
        self.reply(200,body)
    def reply(self,status,body):
        self.send_response(status)
        self.send_header('Content-Type','text/html; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers();self.wfile.write(body)

class UnixHTTPServer(HTTPServer):
    address_family=socket.AF_UNIX
    def handle_error(self,request,client_address):pass

def main():
    if os.environ.get('LISTEN_PID')!=str(os.getpid()) or os.environ.get('LISTEN_FDS')!='1':
        raise SystemExit('Socket activation required')
    inherited=socket.socket(fileno=3)
    if inherited.family!=socket.AF_UNIX or inherited.type!=socket.SOCK_STREAM or inherited.getsockname()!='/run/gta-ike-panel.sock' or not inherited.getsockopt(socket.SOL_SOCKET,socket.SO_ACCEPTCONN):
        raise SystemExit('Unexpected listener')
    server=UnixHTTPServer('/run/gta-ike-panel.sock',Handler,bind_and_activate=False)
    server.socket.close();server.socket=inherited
    server.report_path='/run/gta-ike-report/ike.json'
    server.serve_forever()

if __name__=='__main__':main()

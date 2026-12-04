"""Read-only dividend section: bounded validated local export, no database/network."""
from datetime import datetime,timezone
from decimal import Decimal as D
from html import escape
from .dividend_remote import summarize

LABELS={
    "waiting_payable_date":"Oczekuje na termin wypłaty",
    "refresh_register_required":"Wymagane odświeżenie rejestru",
    "awaiting_payment_evidence":"Termin osiągnięty — brak potwierdzenia wypłaty",
    "review_required":"Wymaga weryfikacji",
}
STATUS={
    "not_connected":"Moduł niepodłączony",
    "unavailable":"Brak spójnego raportu",
    "stale":"Raport nieaktualny — kwoty ukryte",
    "failed":"Ostatnia aktualizacja nieudana",
}
def summary(directory,now=None):
    if directory is None:
        return {"state":"not_connected","research_only":True,"real_trading":False}
    return summarize(directory,now or datetime.now(timezone.utc))

def render_dividends(report):
    def esc(v):return escape(str(v),quote=True)
    def fmt(v):return f"{D(str(v)):.2f}"
    out=["<section><h2>Global — dywidendy</h2>",
         "<p>Należności brutto w USD, nie gotówka. Brak automatycznego księgowania i potwierdzonych wypłat.</p>"]
    if report.get("state")!="entitlement_register":
        out+=["<p>",esc(STATUS.get(report.get("state"),"Stan nieznany")),"</p></section>"]
        return "".join(out)
    out+=["<p>Rejestr: ",esc(report["checked_utc"])," · zdarzenia: ",esc(report["registered_entitlements"]),
          " · do weryfikacji: ",esc(report["review_required"]),"</p>"]
    out+=["<p>Podatek i kwota netto: nie rozliczono. Model podatkowy pozostaje w środowisku testowym.</p>",
          "<div class=\"scroll\"><table><thead><tr><th>Portfel</th><th>Oczekujące USD</th><th>Po terminie USD</th><th>Do weryfikacji USD</th></tr></thead><tbody>"]
    fields=("pending_gross_usd","due_unreconciled_gross_usd","frozen_gross_usd")
    for a,t in sorted(report["accounts"].items()):
        out.append("<tr><td>"+esc(a)+"</td>"+"".join("<td>"+esc(fmt(t[k]))+"</td>" for k in fields)+"</tr>")
    out.append("</tbody></table></div><h3>Terminy wypłat</h3><div class=\"scroll\"><table><thead><tr><th>Portfel</th><th>Ticker</th><th>Data wypłaty</th><th>Brutto USD</th><th>Stan</th></tr></thead><tbody>")
    for r in report["events"]:
        cells=[r["account"],r["ticker"],r["payable_date"],fmt(r["gross_usd"]),LABELS.get(r.get("settlement_state"),"Nieznany")]
        out.append("<tr>"+"".join("<td>"+esc(v)+"</td>" for v in cells)+"</tr>")
    out.append("</tbody></table></div><p>Kwoty według czasu rejestru. Osiągnięcie terminu nie jest potwierdzeniem zapłaty. Rebalancing pozostaje zablokowany dla nierozliczonych zdarzeń.</p></section>")
    return "".join(out)

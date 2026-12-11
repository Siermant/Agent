"""Read-only dividend section: bounded validated local export, no database/network."""
from datetime import datetime,timezone
from decimal import Decimal as D
from html import escape
from .dividend_remote import summarize, summarize_candidates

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
    at=now or datetime.now(timezone.utc)
    report=summarize(directory,at)
    if report.get('state')=='entitlement_register':
        report['candidate_review']=summarize_candidates(directory,at)
    return report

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
    candidates=report.get("candidate_review",{})
    if candidates.get("state")=="candidate_review":
        out.append("<h3>Automatycznie wykryte zdarzenia dywidendowe</h3>")
        out.append("<p>Wykryte: "+esc(candidates["candidate_count"])+" · unikalne zdarzenia: "+esc(candidates["unique_event_count"])+" · wymagają dowodu emitenta: "+esc(candidates["issuer_evidence_required"])+" · wymagają ręcznej kontroli: "+esc(candidates["review_required"])+"</p>")
        pending=[e for e in candidates["events"] if e["verification_state"] in ("issuer_evidence_required","review_required")]
        if pending:
            out.append("<div class=\"scroll\"><table><thead><tr><th>Portfel</th><th>Spółka</th><th>Ex-date</th><th>Kwota z feedu</th><th>Waluta</th><th>Stan / powód</th></tr></thead><tbody>")
            for e in pending:
                reasons=", ".join(e["reasons"])
                cells=[e["account"],e["ticker"],e["ex_date"] or "—",e["reported_rate"] or "—",e["currency_status"],("Wymaga dowodu emitenta" if e["verification_state"]=="issuer_evidence_required" else "Wymaga kontroli")+(": "+reasons if reasons else "")]
                out.append("<tr>"+ "".join("<td>"+esc(v)+"</td>" for v in cells)+"</tr>")
            out.append("</tbody></table></div>")
        else:
            out.append("<p>Brak nowych zdarzeń oczekujących na dowód emitenta lub ręczną kontrolę.</p>")
    elif candidates.get("state") in ("unavailable","stale","failed"):
        out.append("<p>Kolejka nowych zdarzeń: "+esc(STATUS.get(candidates.get("state"),"Niedostępna"))+"</p>")
    out.append("</section>")
    return "".join(out)

"""Read-only prior-day USD reference FX for simulated dividend processing.

Uses archived NBP Table A, not an executable conversion or tax determination.
The conservative availability bound is midnight after the effective date in
Poland; the API does not supply a historical publication timestamp.
"""
import argparse
import json
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo
from .alpaca_data import NY
from .equity_data import moment
from .fx_reference import rates
from .history import get_json, prior_rate

WARSAW = ZoneInfo("Europe/Warsaw")

def reference(processing_at, *, request=get_json, clock=None):
    if processing_at.utcoffset() is None:
        raise ValueError("Processing time requires timezone")
    now = (clock or (lambda: datetime.now(timezone.utc)))()
    if now.utcoffset() is None or processing_at > now:
        raise ValueError("Future processing time is not allowed")
    day = processing_at.astimezone(NY).date()
    # Exclude same-day rates in either timezone.
    cutoff = min(day, processing_at.astimezone(WARSAW).date())
    data = rates("USD", cutoff-timedelta(days=7), cutoff-timedelta(days=1), request)
    fx_day, value = prior_rate(cutoff, data, sorted(data))
    available = datetime.combine(fx_day+timedelta(days=1),time(),WARSAW).astimezone(timezone.utc)
    if available > processing_at or not 1 <= (day-fx_day).days <= 7 or not 0 < value <= 100:
        raise ValueError("Unavailable or invalid reference FX")
    return {"state":"reference_fx","source":"nbp_table_a_prior_day",
            "processing_at":processing_at.astimezone(timezone.utc).isoformat(),
            "simulation_date":day.isoformat(),"fx_date":fx_day.isoformat(),
            "pln_per_usd":str(value),"fx_available_at":available.isoformat(),
            "availability_basis":"conservative_end_of_nbp_effective_date",
            "actual_publication_timestamp_verified":False,
            "research_only":True,"real_trading":False,
            "cash_posting_allowed":False}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--at",type=moment,help="Historical processing timestamp with timezone")
    args=parser.parse_args()
    try:
        out=reference(args.at or datetime.now(timezone.utc))
        print(json.dumps(out,indent=2,allow_nan=False))
    except Exception as exc:
        print(json.dumps({"state":"failed","error_type":type(exc).__name__,
                          "cash_posting_allowed":False,"real_trading":False}))
        return 1
    return 0

if __name__=="__main__":
    raise SystemExit(main())

"""Paired price-only / dividend-aware marks on disposable ledger copies."""
import shutil
import sqlite3
import tempfile
from contextlib import closing
from decimal import Decimal as D
from pathlib import Path
from .dividend_migration import FLAGS,TABLES,reconcile,fingerprint,create_cash_schema
from .dividend_multiday import cycle_in_transaction,historical
from .dividend_settlement import plan
from .dividend_workflow import SCENARIO
from .global_paper_initial import ACCOUNTS,CAPITAL,IDS
from .global_paper_mark import mark
from .ledger import Ledger,utc
from .equity_data import moment
from .history import get_json
from ops.snapshot_dividend_inputs import copy_published

def snapshots(db):
    return set(db.execute("SELECT account,at,equity FROM snapshots"))

def risk_mark_in_transaction(db,report,at,baseline):
    if not db.in_transaction:
        raise ValueError("Caller must own the write transaction")
    ledger=Ledger.__new__(Ledger)
    rows=[]
    db.row_factory=None
    credits,seen=historical(db,plan(report,at),at)
    reconcile(db,modeled_credits=credits)
    before=fingerprint(db)
    old=snapshots(db)
    if any(moment(stamp)>=at for _,stamp,_ in old):
        raise ValueError("New mark must be after all previous snapshots")
    db.row_factory=sqlite3.Row
    for b in baseline["accounts"]:
        a=b["account"]
        row,pos=ledger._account(db,a)
        observed={p["ticker"]:D(p["quantity"]) for p in b["positions"]}
        if observed!={IDS[k]:v for k,v in pos.items()}:
            raise ValueError("Paired holdings mismatch")
        cash=D(row["cash"])
        if cash!=D(b["cash_pln"])+credits.get(a,D(0)):
            raise ValueError("Paired cash mismatch")
        invested=D(b["invested_pln"])
        equity=cash+invested
        blocked,day,week,peak=ledger._snapshot(db,row,equity,at)
        rows.append(dict(account=a,price_only_equity_pln=b["equity_pln"],
            dividend_aware_equity_pln=str(equity),cash_pln=str(cash),
            cumulative_modeled_credit_pln=str(credits.get(a,D("0.00"))),
            pnl_pln=str(equity-CAPITAL),return_pct=str((equity/CAPITAL-1)*100),
            daily_return_pct=str((equity/day-1)*100),
            weekly_return_pct=str((equity/week-1)*100),
            drawdown_pct=str((1-equity/peak)*100),
            price_only_risk_blocked=b["risk_blocked"],modeled_risk_blocked=blocked,
            effective_rebalance_allowed=False))
    db.row_factory=None
    after=fingerprint(db)
    if any(after[t]!=before[t] for t in ("positions","fills","initial_receipt")):
        raise ValueError("Risk marking changed immutable opening data")
    new=snapshots(db)
    if not old<=new or len(new-old)!=len(ACCOUNTS):
        raise ValueError("Historical mark was overwritten")
    reconcile(db,modeled_credits=credits)
    return rows

def atomic_cycle(db,report,at,baseline,*,request=get_json):
    if db.in_transaction or db.row_factory is not None:
        raise ValueError("Expected standalone tuple-row connection")
    db.execute("BEGIN IMMEDIATE")
    try:
        original=fingerprint(db)
        noncash=db.execute("SELECT id,initial,peak,day,day_equity,week,week_equity FROM accounts ORDER BY id").fetchall()
        cash=cycle_in_transaction(db,report,at,original,noncash,request=request)
        rows=risk_mark_in_transaction(db,report,at,baseline)
        db.commit()
        return cash,rows
    except BaseException:
        db.rollback()
        raise
    finally:
        db.row_factory=None

def rehearse(source,steps,*,scenario,request=get_json):
    """Run sequential cash cycles and paired marks with one common price input."""
    if scenario!=SCENARIO or not 1<=len(steps)<=32:
        raise ValueError("Explicit bounded research sequence required")
    with tempfile.TemporaryDirectory(prefix="gta-dividend-risk-") as tmp:
        root=Path(tmp)
        baseline_dir=root/"baseline"
        baseline_dir.mkdir()
        original_path=baseline_dir/"global-paper.db"
        copy_published(source,original_path)
        candidate=root/"candidate.db"
        shutil.copyfile(original_path,candidate)
        candidate.chmod(0o600)
        with closing(sqlite3.connect(candidate,isolation_level=None)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            opened=reconcile(db)
            if {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}!=set(TABLES):
                raise ValueError("Unexpected original schema")
            create_cash_schema(db)
            initial_count=len(snapshots(db))
        previous=moment(opened["opened_utc"])
        results=[]
        for report,at,quote in steps:
            at=utc(at)
            if at<=previous:
                raise ValueError("Strictly increasing mark time required")
            with closing(sqlite3.connect(candidate,isolation_level=None)) as db:
                if any(moment(stamp)>=at for _,stamp,_ in snapshots(db)):
                    raise ValueError("New mark overlaps source history")
            baseline=mark(baseline_dir,lambda _:quote,lambda:at)
            if baseline.get("state")!="valued":
                raise ValueError("Qualified paired price mark required")
            with closing(sqlite3.connect(candidate,isolation_level=None)) as db:
                db.execute("PRAGMA foreign_keys=ON")
                cash,rows=atomic_cycle(db,report,at,baseline,request=request)
            results.append(dict(valued_at=at.isoformat(),new_cash_events=cash["new_cash_events"],
                                total_cash_events=cash["total_cash_events"],fx_requested=cash["fx_requested"],
                                accounts=rows))
            previous=at
        with closing(sqlite3.connect(candidate)) as db:
            count=len(snapshots(db))
        if count!=initial_count+len(steps)*len(ACCOUNTS):
            raise ValueError("Unexpected risk history size")
        return dict(FLAGS,state="risk_rehearsal_ok",**opened,
                    original_snapshots=initial_count,new_snapshots=count-initial_count,
                    risk_recalculated=True,risk_scope="disposable_candidate_only",
                    candidate_disposable=True,cycles=results)

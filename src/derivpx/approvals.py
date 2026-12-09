"""Maker-checker for hedges. The agent proposes a delta hedge (HED-xxxxx); a named head of desk approves it, and
only then is the hedge booked into the book as a stock position.

* The proposal is hashed when made; an edited proposal cannot be approved.
* The checker must be a named person, not the maker and not a machine identity; DERIVPX_CHECKERS, if set, is the
  list of authorised approvers.
* Approval re-runs the risk: a hedge that no longer reduces the book's delta (the book moved since) is refused.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone

from .audit import AuditLog
from .book import Position, risk
from .store import Store

_MACHINE = re.compile(r"(^|[^a-z])(agent|bot|system|service|svc|auto|automation|robot|ai|mcp)([^a-z]|$)", re.I)


class ApprovalError(ValueError):
    pass


def check_checker(checker: str, maker: str) -> None:
    name = (checker or "").strip()
    if not name or name.lower() == maker.lower() or _MACHINE.search(name):
        raise ApprovalError("the checker must be a named person other than the maker (four-eyes)")
    allowed = {c.strip().lower() for c in os.environ.get("DERIVPX_CHECKERS", "").split(",") if c.strip()}
    if allowed and name.lower() not in allowed:
        raise ApprovalError(f"{name} is not an authorised approver")


def _hash(p: dict) -> str:
    body = {k: p[k] for k in ("book", "symbol", "payload", "note")} | {"shares": float(p["shares"])}
    body = json.dumps(body, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()


def create(store: Store, run_id: str, maker: str, book: str, symbol: str, shares: float, payload: dict, note: str):
    n = store.db.execute("SELECT COUNT(*) FROM proposals").fetchone()[0] + 1
    pid = f"HED-{n:05d}"
    p = {"book": book, "symbol": symbol, "shares": shares, "payload": payload, "note": note}
    with store.db:
        store.db.execute(
            "INSERT INTO proposals (id, run_id, book, symbol, shares, payload, note, maker, content_hash) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (pid, run_id, book, symbol, shares, json.dumps(payload), note, maker, _hash(p)),
        )
    return pid


def get(store: Store, pid: str) -> dict | None:
    r = store.db.execute("SELECT * FROM proposals WHERE id = ?", (pid,)).fetchone()
    return dict(r) | {"payload": json.loads(r["payload"])} if r else None


def list_(store: Store, status: str | None = None, run_id: str | None = None, book: str | None = None):
    sql, args = "SELECT id FROM proposals WHERE 1=1", []
    for col, v in (("status", status), ("run_id", run_id), ("book", book)):
        if v:
            sql += f" AND {col} = ?"
            args.append(v)
    return [get(store, r["id"]) for r in store.db.execute(sql + " ORDER BY rowid", args)]


def _decide(store: Store, pid: str, status: str, checker: str) -> None:
    with store.db:
        store.db.execute(
            "UPDATE proposals SET status = ?, checker = ?, decided_at = ? WHERE id = ?",
            (status, checker, datetime.now(timezone.utc).isoformat(timespec="seconds"), pid),
        )


def approve(store: Store, pid: str, checker: str, audit: AuditLog) -> dict:
    p = get(store, pid)
    if p is None:
        raise ApprovalError(f"unknown proposal {pid}")
    if p["status"] != "pending":
        raise ApprovalError(f"{pid} is {p['status']}")
    check_checker(checker, p["maker"])
    if _hash(p) != p["content_hash"]:
        raise ApprovalError(f"{pid} was modified after it was proposed; it cannot be approved")
    book, sym = p["book"], p["symbol"]
    before = risk(store.positions(book), store.limits(book))["by_underlying"][sym]["delta_usd"]
    hedge = Position(f"H-{pid}", book, sym, "stock", p["shares"], note=f"hedge {pid} approved by {checker}")
    after = risk(store.positions(book) + [hedge], store.limits(book))["by_underlying"][sym]["delta_usd"]
    if abs(after) >= abs(before):
        raise ApprovalError(f"{pid} no longer reduces {book} {sym} delta (book moved); re-propose")
    store.add_position(hedge, pid)
    _decide(store, pid, "approved", checker)
    audit.write(
        "approval", p["run_id"], proposal=pid, book=book, symbol=sym, shares=p["shares"], checker=checker,
        decision="approved", delta_usd_before=before, delta_usd_after=after, content_hash=p["content_hash"],
    )  # fmt: skip
    return {"proposal": pid, "book": book, "booked": hedge.label(), "delta_usd_before": before,
            "delta_usd_after": after}  # fmt: skip


def reject(store: Store, pid: str, checker: str, audit: AuditLog, note: str) -> None:
    p = get(store, pid)
    if p is None or p["status"] != "pending":
        raise ApprovalError(f"{pid} is not pending")
    check_checker(checker, p["maker"])
    if not note.strip():
        raise ApprovalError("a rejection needs a reason")
    _decide(store, pid, "rejected", checker)
    audit.write("approval", p["run_id"], proposal=pid, checker=checker, decision="rejected", note=note)

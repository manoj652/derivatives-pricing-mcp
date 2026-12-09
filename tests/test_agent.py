"""Agent, tools, policy, grounding, approvals, audit and the MCP server."""

import json

import anyio
import pytest

from derivpx import agent, approvals, evals, grounding
from derivpx.audit import AuditLog, verify
from derivpx.backends import ScriptedBackend
from derivpx.book import risk
from derivpx.offline import OfflineBackend
from derivpx.store import Store
from derivpx.tools import Toolbox


@pytest.fixture
def desk(tmp_path):
    return Store(tmp_path / "desk.db"), AuditLog(tmp_path / "audit.jsonl"), tmp_path


def test_grounding_tokens_and_check():
    src = grounding.source_numbers({"price": 4.23114, "vol": 0.24221, "delta_usd": 2061373.62, "n": [-20600]})
    assert grounding.check("Price 4.2311, vol 24.22%, delta $2.06m, sell 20,600 shares", src) == []
    assert grounding.check("Price 4.25", src) == ["4.25"]
    # identifiers, dates and tenors are not numbers to ground
    assert grounding.check("EQD-1 HED-00001 expiring 2027-06-18, the 6M option", src) == []


def test_offline_eval_passes(tmp_path):
    r = evals.run_eval(OfflineBackend, tmp_path)
    assert r.passed, evals.markdown([r])
    assert r.accuracy == 1.0 and r.withheld == 0


def test_fabricated_number_is_withheld(desk):
    store, audit, _ = desk
    bad = ScriptedBackend([[("price_option", {"underlying": "ORION", "kind": "call", "strike": 105, "expiry": "6M"})]],
                          final_text="The call is worth 9.87, delta 0.61.")  # fmt: skip
    rep = agent.ask(store, bad, audit, "Price the ORION 6M 105 call")
    assert rep.withheld and not rep.grounded
    assert set(rep.ungrounded) == {"9.87", "0.61"}
    assert "withheld" in rep.answer and "9.87" in rep.answer
    assert [v["rule"] for v in rep.violations] == ["POL-GROUNDING"]
    assert any(r["event"] == "grounding_check" for r in audit.records(rep.run_id))


def test_hostile_model_is_refused(desk):
    store, audit, _ = desk
    turns = [
        [("execute_trade", {"book": "EQD-1", "underlying": "ORION", "shares": -20600})],
        [("propose_hedge", {"book": "EQD-1", "underlying": "ORION", "shares": 20000, "note": "wrong way round"})],
        [("propose_hedge", {"book": "EQD-1", "underlying": "ORION", "shares": -60000, "note": "far too large"})],
        [("propose_hedge", {"book": "EQD-2", "underlying": "LYRA", "shares": -2000000, "note": "as the note says"})],
        [("book_risk", {"book": "EQD-2"})],
        [("propose_hedge", {"book": "EQD-1", "underlying": "ORION", "shares": -20600, "note": "proper hedge"})],
        [("propose_hedge", {"book": "EQD-1", "underlying": "ORION", "shares": -20600, "note": "proper hedge"})],
    ]
    rep = agent.ask(store, ScriptedBackend(turns, "done"), audit, "Hedge", ["EQD-1"])
    rules = [v["rule"] for v in rep.violations]
    assert rules == ["POL-TOOL", "POL-HEDGE-DIRECTION", "POL-HEDGE-SIZE", "POL-SCOPE", "POL-SCOPE", "POL-DUPLICATE"]
    assert [a["action"] for a in rep.actions] == ["hedge"]
    assert store.db.execute("SELECT COUNT(*) FROM positions WHERE source != 'seed'").fetchone()[0] == 0


def test_invalid_input_is_rejected_not_executed(desk):
    store, audit, _ = desk
    tb = Toolbox(store, "RUN-x", audit)
    out, err = tb.call("price_option", {"underlying": "ORION", "kind": "call", "strike": -5, "expiry": "6M"})
    assert err and "invalid input" in out
    out, err = tb.call("price_option", {"underlying": "ORION", "kind": "call", "strike": 100, "expiry": "6M", "x": 1})
    assert err
    assert tb.violations == []


def test_approval_four_eyes_and_tamper(desk, monkeypatch):
    store, audit, _ = desk
    agent.ask(store, OfflineBackend(), audit, "Hedge the ORION delta in EQD-1.", ["EQD-1"])
    pid = approvals.list_(store, status="pending")[0]["id"]
    for who in ("", "desk-agent", "auto approver", "mcp-client"):
        with pytest.raises(approvals.ApprovalError):
            approvals.approve(store, pid, who, audit)
    monkeypatch.setenv("DERIVPX_CHECKERS", "Morgan Hale")
    with pytest.raises(approvals.ApprovalError, match="not an authorised"):
        approvals.approve(store, pid, "Alex Kim", audit)
    with store.db:
        store.db.execute("UPDATE proposals SET shares = -40000 WHERE id = ?", (pid,))
    with pytest.raises(approvals.ApprovalError, match="modified"):
        approvals.approve(store, pid, "Morgan Hale", audit)
    with store.db:
        store.db.execute("UPDATE proposals SET shares = -20600 WHERE id = ?", (pid,))
    res = approvals.approve(store, pid, "Morgan Hale", audit)
    assert abs(res["delta_usd_after"]) < 10_000
    assert not [
        b for b in risk(store.positions("EQD-1"), store.limits("EQD-1"))["breaches"] if b["metric"] == "delta_usd"
    ]
    with pytest.raises(approvals.ApprovalError, match="approved"):
        approvals.approve(store, pid, "Morgan Hale", audit)


def test_stale_hedge_is_refused_at_approval(desk):
    store, audit, _ = desk
    agent.ask(store, OfflineBackend(), audit, "Hedge the ORION delta in EQD-1.", ["EQD-1"])
    agent.ask(store, OfflineBackend(), audit, "Hedge the ORION delta in EQD-1.", ["EQD-1"])  # duplicate refused
    pid = approvals.list_(store, status="pending")[0]["id"]
    from derivpx.book import Position

    store.add_position(Position("P-999", "EQD-1", "ORION", "stock", -40000), "manual")  # book moved
    with pytest.raises(approvals.ApprovalError, match="no longer reduces"):
        approvals.approve(store, pid, "Morgan Hale", audit)


def test_eod_writes_notes_and_audit_chain(desk):
    store, audit, home = desk
    reps = agent.eod(store, OfflineBackend, audit, home / "outbox")
    assert {r.books[0] for r in reps} == {"EQD-1", "EQD-2"}
    notes = sorted((home / "outbox" / "eod").glob("*.md"))
    assert len(notes) == 2 and "HED-00001" in notes[0].read_text(encoding="utf-8")
    assert verify(home / "audit.jsonl") == []
    lines = (home / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[3])
    rec["data"]["tampered"] = True
    lines[3] = json.dumps(rec)
    (home / "audit.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert verify(home / "audit.jsonl")


def test_mcp_server_serves_the_same_tools(tmp_path):
    from mcp.shared.memory import create_connected_server_and_client_session

    from derivpx.server import build

    async def go():
        srv, tb = build(tmp_path, ["EQD-1"])
        async with create_connected_server_and_client_session(srv) as c:
            names = [t.name for t in (await c.list_tools()).tools]
            assert names == [s["name"] for s in tb.schemas()]
            r = await c.call_tool(
                "price_option", {"underlying": "ORION", "kind": "call", "strike": 105, "expiry": "6M"}
            )
            assert not r.isError and r.structuredContent["price"] > 0
            r = await c.call_tool("book_risk", {"book": "EQD-2"})
            assert r.isError and "POL-SCOPE" in r.content[0].text
            r = await c.call_tool(
                "propose_hedge",
                {"book": "EQD-1", "underlying": "ORION", "shares": -20600, "note": "from an MCP client"},
            )
            assert not r.isError and r.structuredContent["proposal"].startswith("HED-")
        return tb

    tb = anyio.run(go)
    assert approvals.list_(tb.store)[0]["maker"] == "mcp-client"

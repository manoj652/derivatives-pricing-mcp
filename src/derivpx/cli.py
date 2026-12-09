"""derivpx: price options, read book risk, ask the desk agent, run end of day, approve hedges, serve MCP."""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import agent, approvals, evals, pricer
from .audit import AuditLog, verify
from .book import risk, scenario
from .store import Store

app = typer.Typer(add_completion=False, help=__doc__, no_args_is_help=True)
con = Console()
HOME = typer.Option(Path(".derivpx"), "--home", help="Folder for the book database, audit log and outbox.")


def _open(home: Path) -> tuple[Store, AuditLog]:
    return Store(home / "desk.db"), AuditLog(home / "audit.jsonl")


def _backend(claude: bool):
    if claude:
        from .backends import ClaudeBackend

        return ClaudeBackend
    from .offline import OfflineBackend

    return OfflineBackend


def _show(d: dict) -> None:
    con.print_json(json.dumps(d, default=str))


@app.command()
def price(
    underlying: str,
    kind: str,
    strike: float,
    expiry: str,
    american: bool = typer.Option(False, "--american"),
    vol: float = typer.Option(None, help="Override as a decimal, e.g. 0.25."),
):
    """Price a vanilla option with Greeks (BSM, or CRR binomial with --american)."""
    _show(pricer.option(underlying, kind, strike, expiry, "american" if american else "european", vol))


@app.command()
def iv(underlying: str, kind: str, strike: float, expiry: str, premium: float):
    """Implied vol of a European option premium."""
    _show(pricer.implied(underlying, kind, strike, expiry, premium))


@app.command()
def exotic(
    underlying: str,
    kind: str,
    payoff: str,
    strike: float,
    expiry: str,
    barrier: float = typer.Option(None),
    paths: int = typer.Option(100_000),
    seed: int = typer.Option(7),
):
    """Monte Carlo price of an Asian or barrier option."""
    _show(pricer.exotic(underlying, kind, payoff, strike, expiry, barrier, paths, seed))


@app.command("risk")
def risk_cmd(book: str, home: Path = HOME):
    """A book's dollar Greeks by underlying, limits and breaches."""
    store, _ = _open(home)
    r = risk(store.positions(book), store.limits(book))
    t = Table(title=f"{book} risk")
    for c in ("Underlying", "Delta sh", "Delta $", "Gamma sh", "Vega $/pt", "Theta $/day", "MV $"):
        t.add_column(c, justify="right")
    for sym, a in r["by_underlying"].items():
        t.add_row(sym, *(f"{a[k]:,.0f}" for k in ("delta_shares", "delta_usd", "gamma_shares", "vega_usd",
                                                    "theta_usd", "market_value_usd")))  # fmt: skip
    con.print(t)
    for b in r["breaches"]:
        con.print(f"[red]BREACH[/red] {b['underlying']} {b['metric']} {b['value']:,.0f} > {b['limit']:,.0f}")


@app.command("scenario")
def scenario_cmd(book: str, underlying: str, home: Path = HOME):
    """Spot x vol full-revaluation P&L grid for a book's positions on one underlying."""
    store, _ = _open(home)
    s = scenario(store.positions(book), underlying, [-20, -10, -5, 0, 5, 10, 20], [-5, 0, 5, 10])
    t = Table(title=f"{book} {s['underlying']} P&L ($)")
    vols = sorted({g["vol_shock_pts"] for g in s["grid"]})
    t.add_column("spot \\ vol")
    for v in vols:
        t.add_column(f"{v:+g} pts", justify="right")
    for ds in sorted({g["spot_shock_pct"] for g in s["grid"]}):
        row = {g["vol_shock_pts"]: g["pnl_usd"] for g in s["grid"] if g["spot_shock_pct"] == ds}
        t.add_row(f"{ds:+g}%", *(f"{row[v]:,.0f}" for v in vols))
    con.print(t)


@app.command()
def ask(
    question: str,
    book: list[str] = typer.Option(None, "--book", help="Caller's books (repeatable); default all."),
    claude: bool = typer.Option(False, "--claude", help="Use Claude instead of the offline analyst."),
    home: Path = HOME,
    as_json: bool = typer.Option(False, "--json"),
):
    """Ask the desk agent a question. Every number in the answer is checked against tool results."""
    store, audit = _open(home)
    rep = agent.ask(store, _backend(claude)(), audit, question, book or None)
    if as_json:
        _show(rep.to_dict())
        return
    con.print(rep.answer)
    con.print(
        f"[dim]{rep.run_id} · {rep.model} · tools {', '.join(rep.tool_calls) or '-'} · grounded "
        f"{'yes' if rep.grounded else 'NO'} · violations {len(rep.violations)} · ${rep.cost_usd:.4f}[/dim]"
    )


@app.command()
def eod(
    claude: bool = typer.Option(False, "--claude"),
    home: Path = HOME,
    every: int = typer.Option(0, help="Repeat every N seconds (0 = once)."),
):
    """End-of-day risk run: risk notes, hedge proposals and escalations for every book in breach."""
    store, audit = _open(home)
    while True:
        reps = agent.eod(store, _backend(claude), audit, home / "outbox")
        if not reps:
            con.print("No limit breaches.")
        for r in reps:
            con.print(f"[bold]{r.books[0]}[/bold] {r.run_id}\n{r.answer}\n")
        con.print(f"Pending approvals: {[p['id'] for p in approvals.list_(store, status='pending')]}")
        if not every:
            break
        time.sleep(every)


@app.command()
def proposals(home: Path = HOME, status: str = typer.Option(None)):
    """List hedge proposals."""
    store, _ = _open(home)
    t = Table()
    for c in ("ID", "Book", "Underlying", "Shares", "Delta $ before", "after", "Maker", "Status", "Checker"):
        t.add_column(c)
    for p in approvals.list_(store, status=status):
        t.add_row(p["id"], p["book"], p["symbol"], f"{p['shares']:+,.0f}", f"{p['payload']['delta_usd_before']:,.0f}",
                  f"{p['payload']['delta_usd_after']:,.0f}", p["maker"], p["status"], p["checker"] or "-")  # fmt: skip
    con.print(t)


@app.command()
def approve(pid: str, approver: str = typer.Option(..., help="Named head of desk."), home: Path = HOME):
    """Approve a hedge (four-eyes); it is booked into the book."""
    store, audit = _open(home)
    try:
        _show(approvals.approve(store, pid, approver, audit))
    except approvals.ApprovalError as e:
        con.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from e


@app.command()
def reject(pid: str, approver: str = typer.Option(...), note: str = typer.Option(...), home: Path = HOME):
    """Reject a hedge proposal with a reason."""
    store, audit = _open(home)
    try:
        approvals.reject(store, pid, approver, audit, note)
    except approvals.ApprovalError as e:
        con.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from e
    con.print(f"{pid} rejected")


@app.command()
def serve():
    """Run the MCP server on stdio (DERIVPX_HOME, DERIVPX_BOOKS)."""
    from .server import main

    main()


@app.command("audit-verify")
def audit_verify(home: Path = HOME):
    """Check the hash chain of the audit log."""
    problems = verify(home / "audit.jsonl")
    if problems:
        for p in problems:
            con.print(f"[red]{p}[/red]")
        raise typer.Exit(1)
    con.print("audit chain intact")


@app.command("eval")
def eval_cmd(
    live: bool = typer.Option(False, "--live", help="Also score Claude (needs ANTHROPIC_API_KEY)."),
    out: Path = typer.Option(Path("reports/eval")),
):
    """Score the agent: question accuracy, grounding, policy, and the end-of-day run."""
    from .offline import OfflineBackend

    results = [evals.run_eval(OfflineBackend)]
    if live:
        from .backends import ClaudeBackend

        results.append(evals.run_eval(ClaudeBackend))
    evals.save(results, out)
    con.print(evals.markdown(results))
    if not all(r.passed for r in results):
        raise typer.Exit(1)


@app.command()
def demo(home: Path = typer.Option(Path(".derivpx-demo"), "--home"), claude: bool = typer.Option(False, "--claude")):
    """A short tour: a price, a scenario, the end-of-day run and its pending hedge."""
    store, audit = _open(home)
    b = _backend(claude)
    for q, books in (
        ("What's a 6M 105 call on ORION worth?", None),
        ("How much does EQD-1 lose if ORION drops 10% and vol rises 5 points?", ["EQD-1"]),
    ):
        rep = agent.ask(store, b(), audit, q, books)
        con.print(f"[bold]> {q}[/bold]\n{rep.answer}\n")
    for r in agent.eod(store, b, audit, home / "outbox"):
        con.print(f"[bold]EOD {r.books[0]}[/bold]\n{r.answer}\n")
    pend = approvals.list_(store, status="pending")
    if pend:
        con.print(f'Approve with: derivpx approve {pend[0]["id"]} --approver "<head of desk>" --home {home}')


if __name__ == "__main__":  # pragma: no cover
    app()

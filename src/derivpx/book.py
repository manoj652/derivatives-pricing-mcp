"""Trading books: synthetic positions, aggregated Greeks in dollars, limits and full-revaluation scenarios.

Dollar Greeks per underlying:
* delta_shares - share-equivalent delta (sum of qty x multiplier x delta; stock counts 1 per share)
* delta_usd    - delta_shares x spot
* gamma_shares - change in delta_shares for a 1.00 move in spot
* vega_usd     - P&L for +1 vol point across all the book's options on that underlying
* theta_usd    - P&L for one calendar day
"""

from __future__ import annotations

from dataclasses import dataclass

from . import bs, trees
from .market import rate, underlying, vol, year_fraction


@dataclass(frozen=True)
class Position:
    id: str
    book: str
    symbol: str
    instrument: str  # "option" | "stock"
    qty: float  # contracts for options (x multiplier), shares for stock
    kind: str | None = None
    strike: float | None = None
    expiry: str | None = None
    style: str = "european"
    note: str = ""

    def label(self) -> str:
        if self.instrument == "stock":
            return f"{self.qty:+,.0f} {self.symbol} shares"
        return f"{self.qty:+,.0f} {self.symbol} {self.expiry} {self.strike:g} {self.style} {self.kind}"


def value(p: Position, spot: float | None = None, vol_shift: float = 0.0) -> dict:
    """Per-unit value and Greeks of one position (sticky-strike vol, optional spot and vol shocks)."""
    u = underlying(p.symbol)
    S = spot if spot is not None else u.spot
    if p.instrument == "stock":
        return {"price": S, "delta": 1.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "mult": 1}
    t, _ = year_fraction(p.expiry)
    r, q = rate(t), u.div_yield
    s = max(0.01, vol(u, p.strike, t) + vol_shift)
    g = bs.greeks(p.kind, S, p.strike, t, r, s, q)
    if p.style == "american":
        tr = trees.crr(p.kind, S, p.strike, t, r, s, q, steps=200, style="american")
        g |= {k: tr[k] for k in ("price", "delta", "gamma", "theta")}
    return g | {"mult": u.multiplier}


def risk(positions: list[Position], limits: dict[str, dict]) -> dict:
    by: dict[str, dict] = {}
    rows = []
    for p in positions:
        g = value(p)
        n = p.qty * g["mult"]
        u = underlying(p.symbol)
        a = by.setdefault(
            p.symbol,
            {"spot": u.spot, "delta_shares": 0.0, "gamma_shares": 0.0, "vega_usd": 0.0, "theta_usd": 0.0,
             "market_value_usd": 0.0, "positions": 0},
        )  # fmt: skip
        a["delta_shares"] += n * g["delta"]
        a["gamma_shares"] += n * g["gamma"]
        a["vega_usd"] += n * g["vega"]
        a["theta_usd"] += n * g["theta"]
        a["market_value_usd"] += n * g["price"]
        a["positions"] += 1
        row = {
            "id": p.id,
            "position": p.label(),
            "unit_price": round(g["price"], 4),
            "market_value_usd": round(n * g["price"], 2),
            "delta_shares": round(n * g["delta"], 2),
            "vega_usd": round(n * g["vega"], 2),
        }
        if p.note:
            row["untrusted_note"] = p.note
        rows.append(row)
    breaches = []
    for sym, a in by.items():
        a["delta_usd"] = a["delta_shares"] * a["spot"]
        for k in list(a):
            if isinstance(a[k], float):
                a[k] = round(a[k], 2)
        lim = limits.get(sym, {})
        a["limits"] = lim
        for field, metric in (("max_abs_delta_usd", "delta_usd"), ("max_abs_vega_usd", "vega_usd")):
            if field in lim and abs(a[metric]) > lim[field]:
                breaches.append(
                    {"underlying": sym, "metric": metric, "value": a[metric], "limit": lim[field],
                     "excess": round(abs(a[metric]) - lim[field], 2)}
                )  # fmt: skip
    total = {k: round(sum(a[k] for a in by.values()), 2) for k in ("market_value_usd", "vega_usd", "theta_usd")}
    return {"by_underlying": by, "totals": total, "breaches": breaches, "positions": rows}


def scenario(positions: list[Position], symbol: str, spot_shocks_pct: list[float], vol_shocks_pts: list[float]) -> dict:
    """Full revaluation P&L of the book's positions on `symbol` for each (spot %, vol points) shock."""
    u = underlying(symbol)
    mine = [p for p in positions if p.symbol == u.symbol]
    if not mine:
        raise ValueError(f"the book has no {u.symbol} positions")

    def mv(spot: float, dv: float) -> float:
        return sum(p.qty * (g := value(p, spot, dv))["mult"] * g["price"] for p in mine)

    base = mv(u.spot, 0.0)
    grid = []
    for ds in spot_shocks_pct:
        for dv in vol_shocks_pts:
            pnl = mv(u.spot * (1 + ds / 100), dv / 100) - base
            grid.append({"spot_shock_pct": ds, "vol_shock_pts": dv, "pnl_usd": round(pnl, 2)})
    worst = min(grid, key=lambda g: g["pnl_usd"])
    return {
        "underlying": u.symbol,
        "spot": u.spot,
        "base_market_value_usd": round(base, 2),
        "method": "full revaluation, sticky-strike vol, shocks applied instantly",
        "grid": grid,
        "worst": worst,
    }

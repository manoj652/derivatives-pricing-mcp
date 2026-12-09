"""One entry point per question a desk asks: resolve market inputs from the snapshot, call the right model, and
return every input next to the result so an answer can be traced back to the numbers that produced it."""

from __future__ import annotations

from . import bs, mc, trees
from .market import AS_OF, forward, rate, underlying, vol, year_fraction


def inputs(symbol: str, strike: float, expiry: str, vol_override: float | None = None) -> dict:
    u = underlying(symbol)
    t, exp = year_fraction(expiry)
    sigma = vol_override if vol_override is not None else vol(u, strike, t)
    return {
        "underlying": u.symbol,
        "spot": u.spot,
        "strike": strike,
        "expiry": exp,
        "valuation_date": AS_OF.isoformat(),
        "years": round(t, 6),
        "rate": round(rate(t), 6),
        "div_yield": u.div_yield,
        "vol": round(sigma, 6),
        "vol_source": "override" if vol_override is not None else "surface",
        "forward": round(forward(u, t), 6),
        "contract_multiplier": u.multiplier,
    }


def _args(i: dict) -> tuple:
    return i["spot"], i["strike"], i["years"], i["rate"], i["vol"], i["div_yield"]


def option(
    symbol: str,
    kind: bs.Kind,
    strike: float,
    expiry: str,
    style: trees.Style = "european",
    vol_override: float | None = None,
    steps: int = 500,
) -> dict:
    i = inputs(symbol, strike, expiry, vol_override)
    S, K, T, r, s, q = _args(i)
    euro = bs.greeks(kind, S, K, T, r, s, q)
    if style == "european":
        g, model = euro, "black-scholes-merton"
    else:
        tr = trees.crr(kind, S, K, T, r, s, q, steps=steps, style="american")
        g = euro | {k: tr[k] for k in ("price", "delta", "gamma", "theta")}
        g["early_exercise_premium"] = tr["price"] - euro["price"]
        model = f"crr-binomial-{steps}"
    lo, hi = bs.bounds(kind, S, K, T, r, q)
    return {
        "kind": kind,
        "style": style,
        "model": model,
        "inputs": i,
        **{k: round(v, 6) for k, v in g.items()},
        "per_contract": round(g["price"] * i["contract_multiplier"], 2),
        "greek_units": "delta/gamma per 1.00 of spot; vega per vol point; theta per calendar day; rho per 1%",
        "european_bounds": [round(lo, 6), round(hi, 6)],
    }


def implied(symbol: str, kind: bs.Kind, strike: float, expiry: str, premium: float) -> dict:
    i = inputs(symbol, strike, expiry)
    S, K, T, r, surface, q = _args(i)
    iv = bs.implied_vol(premium, kind, S, K, T, r, q)
    return {
        "kind": kind,
        "premium": premium,
        "implied_vol": round(iv, 6),
        "surface_vol": surface,
        "vs_surface_vol_points": round((iv - surface) * 100, 4),
        "inputs": i,
        "model": "black-scholes-merton (european)",
    }


def exotic(
    symbol: str,
    kind: bs.Kind,
    payoff: mc.Payoff,
    strike: float,
    expiry: str,
    barrier: float | None = None,
    n_paths: int = 100_000,
    seed: int = 7,
) -> dict:
    i = inputs(symbol, strike, expiry)
    S, K, T, r, s, q = _args(i)
    steps = max(1, min(1000, round(T * 252)))
    res = mc.price(kind, payoff, S, K, T, r, s, q, barrier, n_paths, steps, seed)
    vanilla = bs.price(kind, S, K, T, r, s, q)
    out = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items()}
    out["ci95"] = [round(x, 6) for x in res["ci95"]]
    return {"kind": kind, "model": "monte-carlo-gbm", **out, "vanilla_bs_price": round(vanilla, 6), "inputs": i}

"""A synthetic market snapshot: three made-up underlyings, a rate curve and a parametric vol surface.

None of these are real securities or real market levels. The surface is
    vol(K, T) = atm(T) + skew * m + curvature * m^2,   m = ln(K / F(T))
with atm(T) interpolated linearly in total variance between pillar tenors, floored at 5%.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date

AS_OF = date(2026, 12, 9)
DAY_COUNT = 365.0

# continuously compounded zero rates by tenor in years (synthetic)
RATES = [(0.0833, 0.0410), (0.25, 0.0405), (0.5, 0.0395), (1.0, 0.0380), (2.0, 0.0365), (5.0, 0.0360)]


@dataclass(frozen=True)
class Underlying:
    symbol: str
    name: str
    spot: float
    div_yield: float
    atm: tuple[tuple[float, float], ...]  # (tenor years, atm vol)
    skew: float
    curvature: float
    multiplier: int = 100


UNDERLYINGS = {
    u.symbol: u
    for u in (
        Underlying(
            "ORION", "Orion Dynamics (synthetic single stock)", 100.0, 0.012,
            ((0.25, 0.262), (0.5, 0.248), (1.0, 0.236), (2.0, 0.228)), -0.18, 0.35,
        ),
        Underlying(
            "LYRA", "Lyra Biotech (synthetic single stock)", 48.5, 0.0,
            ((0.25, 0.441), (0.5, 0.412), (1.0, 0.385), (2.0, 0.362)), -0.08, 0.50,
        ),
        Underlying(
            "ATLAS", "Atlas 500 (synthetic equity index)", 5120.0, 0.0145,
            ((0.25, 0.158), (0.5, 0.165), (1.0, 0.172), (2.0, 0.181)), -0.32, 0.60, 10,
        ),
    )
}  # fmt: skip

TENOR = re.compile(r"^(\d{1,3})([DWMY])$")


def underlying(symbol: str) -> Underlying:
    u = UNDERLYINGS.get(symbol.upper())
    if u is None:
        raise ValueError(f"unknown underlying {symbol}; known: {', '.join(UNDERLYINGS)}")
    return u


def year_fraction(expiry: str) -> tuple[float, str]:
    """Expiry as an ISO date or a tenor (3M, 1Y, 2W, 45D) -> (years from AS_OF, ISO date)."""
    s = expiry.strip().upper()
    m = TENOR.match(s)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        days = n * {"D": 1, "W": 7, "M": 365 / 12, "Y": 365}[unit]
        d = date.fromordinal(AS_OF.toordinal() + round(days))
    else:
        try:
            d = date.fromisoformat(s)
        except ValueError as e:
            raise ValueError(f"expiry {expiry!r} is neither an ISO date nor a tenor like 3M or 1Y") from e
    t = (d - AS_OF).days / DAY_COUNT
    if t <= 0:
        raise ValueError(f"expiry {d.isoformat()} is not after the valuation date {AS_OF.isoformat()}")
    if t > 10:
        raise ValueError("expiries beyond 10 years are not supported")
    return t, d.isoformat()


def _interp(points, t: float) -> float:
    if t <= points[0][0]:
        return points[0][1]
    for (t0, v0), (t1, v1) in zip(points, points[1:], strict=False):
        if t <= t1:
            return v0 + (v1 - v0) * (t - t0) / (t1 - t0)
    return points[-1][1]


def rate(t: float) -> float:
    return _interp(RATES, t)


def atm_vol(u: Underlying, t: float) -> float:
    """Linear in total variance between pillars, flat vol outside them."""
    pts = u.atm
    if t <= pts[0][0]:
        return pts[0][1]
    if t >= pts[-1][0]:
        return pts[-1][1]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:], strict=False):
        if t <= t1:
            w = v0 * v0 * t0 + (v1 * v1 * t1 - v0 * v0 * t0) * (t - t0) / (t1 - t0)
            return math.sqrt(w / t)
    return pts[-1][1]  # pragma: no cover


def forward(u: Underlying, t: float) -> float:
    return u.spot * math.exp((rate(t) - u.div_yield) * t)


def vol(u: Underlying, strike: float, t: float) -> float:
    m = math.log(strike / forward(u, t))
    return max(0.05, atm_vol(u, t) + u.skew * m + u.curvature * m * m)


def snapshot(symbol: str) -> dict:
    u = underlying(symbol)
    return {
        "as_of": AS_OF.isoformat(),
        "symbol": u.symbol,
        "name": u.name,
        "spot": u.spot,
        "div_yield": u.div_yield,
        "contract_multiplier": u.multiplier,
        "atm_vol_by_tenor": {f"{t:g}y": v for t, v in u.atm},
        "rate_by_tenor": {f"{t:g}y": r for t, r in RATES},
        "synthetic": True,
    }

"""Black-Scholes-Merton for European options on a dividend-paying underlying (continuous yield q).

Greek units, the way a desk quotes them:
* delta, gamma  - per 1.00 move in the underlying
* vega          - price change per 1 vol point (0.01 in sigma)
* theta         - price change per calendar day (T in years / 365)
* rho           - price change per 1% (0.01) move in the rate
"""

from __future__ import annotations

import math
from typing import Literal

Kind = Literal["call", "put"]
SQRT2 = math.sqrt(2.0)
SQRT2PI = math.sqrt(2.0 * math.pi)


def ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x / SQRT2)


def npdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / SQRT2PI


def check(S: float, K: float, T: float, sigma: float) -> None:
    if S <= 0 or K <= 0:
        raise ValueError("spot and strike must be positive")
    if T <= 0:
        raise ValueError("time to expiry must be positive")
    if sigma <= 0:
        raise ValueError("volatility must be positive")


def d1d2(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> tuple[float, float]:
    sq = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq
    return d1, d1 - sq


def price(kind: Kind, S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    check(S, K, T, sigma)
    d1, d2 = d1d2(S, K, T, r, sigma, q)
    df, dq = math.exp(-r * T), math.exp(-q * T)
    if kind == "call":
        return S * dq * ncdf(d1) - K * df * ncdf(d2)
    return K * df * ncdf(-d2) - S * dq * ncdf(-d1)


def greeks(kind: Kind, S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> dict:
    check(S, K, T, sigma)
    d1, d2 = d1d2(S, K, T, r, sigma, q)
    df, dq, sqt = math.exp(-r * T), math.exp(-q * T), math.sqrt(T)
    pdf = npdf(d1)
    gamma = dq * pdf / (S * sigma * sqt)
    vega = S * dq * pdf * sqt
    common = -S * dq * pdf * sigma / (2 * sqt)
    if kind == "call":
        delta = dq * ncdf(d1)
        theta = common - r * K * df * ncdf(d2) + q * S * dq * ncdf(d1)
        rho = K * T * df * ncdf(d2)
    else:
        delta = -dq * ncdf(-d1)
        theta = common + r * K * df * ncdf(-d2) - q * S * dq * ncdf(-d1)
        rho = -K * T * df * ncdf(-d2)
    return {
        "price": price(kind, S, K, T, r, sigma, q),
        "delta": delta,
        "gamma": gamma,
        "vega": vega / 100,
        "theta": theta / 365,
        "rho": rho / 100,
    }


def bounds(kind: Kind, S: float, K: float, T: float, r: float, q: float = 0.0) -> tuple[float, float]:
    """No-arbitrage (lower, upper) bounds of a European option price."""
    fs, fk = S * math.exp(-q * T), K * math.exp(-r * T)
    if kind == "call":
        return max(fs - fk, 0.0), fs
    return max(fk - fs, 0.0), fk


def implied_vol(
    target: float, kind: Kind, S: float, K: float, T: float, r: float, q: float = 0.0, tol: float = 1e-10
) -> float:
    """Volatility that reproduces `target`: Newton steps kept inside a shrinking bisection bracket."""
    lo_p, hi_p = bounds(kind, S, K, T, r, q)
    if not lo_p < target < hi_p:
        raise ValueError(
            f"price {target:.6g} is outside the no-arbitrage range ({lo_p:.6g}, {hi_p:.6g}); no implied vol"
        )
    lo, hi, v = 1e-6, 5.0, 0.25
    for _ in range(200):
        p = price(kind, S, K, T, r, v, q)
        diff = p - target
        if abs(diff) < tol:
            return v
        if diff > 0:
            hi = v
        else:
            lo = v
        vg = greeks(kind, S, K, T, r, v, q)["vega"] * 100
        nxt = v - diff / vg if vg > 1e-12 else 0.5 * (lo + hi)
        v = nxt if lo < nxt < hi else 0.5 * (lo + hi)
    if hi - lo < 1e-8:
        return v
    raise ValueError("implied vol did not converge")

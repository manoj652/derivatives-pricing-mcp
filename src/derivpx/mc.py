"""Monte Carlo under geometric Brownian motion, seeded and reproducible.

Payoffs: european, asian (arithmetic average, with the closed-form geometric Asian as a control variate),
asian_geometric, and discretely monitored barriers (up/down, in/out). Antithetic variates throughout.
Every result carries its standard error and 95% confidence interval.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from .bs import Kind, check, ncdf

Payoff = Literal["european", "asian", "asian_geometric", "up_and_out", "up_and_in", "down_and_out", "down_and_in"]
BARRIERS = ("up_and_out", "up_and_in", "down_and_out", "down_and_in")


def geometric_asian(kind: Kind, S: float, K: float, T: float, r: float, sigma: float, q: float, n: int) -> float:
    """Closed form for a geometric average over n equally spaced fixings at T/n, 2T/n, ..., T."""
    dt = T / n
    mu = math.log(S) + (r - q - 0.5 * sigma**2) * dt * (n + 1) / 2
    var = sigma**2 * dt * (n + 1) * (2 * n + 1) / (6 * n)
    sg = math.sqrt(var)
    d2 = (mu - math.log(K)) / sg
    d1 = d2 + sg
    eg = math.exp(mu + 0.5 * var)
    df = math.exp(-r * T)
    if kind == "call":
        return df * (eg * ncdf(d1) - K * ncdf(d2))
    return df * (K * ncdf(-d2) - eg * ncdf(-d1))


def paths(S: float, T: float, r: float, sigma: float, q: float, n_paths: int, steps: int, seed: int) -> np.ndarray:
    """(n_paths, steps) spot fixings at T/steps ... T; the second half are antithetic to the first."""
    rng = np.random.default_rng(seed)
    half = (n_paths + 1) // 2
    z = rng.standard_normal((half, steps))
    z = np.concatenate([z, -z])[:n_paths]
    dt = T / steps
    inc = (r - q - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * z
    return S * np.exp(np.cumsum(inc, axis=1))


def price(
    kind: Kind,
    payoff: Payoff,
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    barrier: float | None = None,
    n_paths: int = 100_000,
    steps: int = 126,
    seed: int = 7,
) -> dict:
    check(S, K, T, sigma)
    if not 1_000 <= n_paths <= 1_000_000:
        raise ValueError("n_paths must be between 1,000 and 1,000,000")
    if not 1 <= steps <= 1_000:
        raise ValueError("steps must be between 1 and 1,000")
    if payoff in BARRIERS:
        if barrier is None or barrier <= 0:
            raise ValueError(f"{payoff} needs a positive barrier")
        if payoff.startswith("up") and barrier <= S or payoff.startswith("down") and barrier >= S:
            raise ValueError(f"{payoff} barrier {barrier} is already breached at spot {S}")
    sign = 1.0 if kind == "call" else -1.0
    df = math.exp(-r * T)
    p = paths(S, T, r, sigma, q, n_paths, steps, seed)
    last = p[:, -1]
    out: dict = {"payoff": payoff, "paths": n_paths, "steps": steps, "seed": seed, "antithetic": True}
    if payoff == "european":
        x = np.maximum(sign * (last - K), 0.0)
    elif payoff == "asian_geometric":
        g = np.exp(np.log(p).mean(axis=1))
        x = np.maximum(sign * (g - K), 0.0)
        out["closed_form"] = geometric_asian(kind, S, K, T, r, sigma, q, steps)
    elif payoff == "asian":
        a = p.mean(axis=1)
        x = np.maximum(sign * (a - K), 0.0)
        g = np.maximum(sign * (np.exp(np.log(p).mean(axis=1)) - K), 0.0)
        exact = geometric_asian(kind, S, K, T, r, sigma, q, steps) / df
        cov = np.cov(x, g)
        beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
        plain_se = df * x.std(ddof=1) / math.sqrt(n_paths)
        x = x - beta * (g - exact)
        out["control_variate"] = {"beta": float(beta), "se_without": float(plain_se)}
    else:
        up = payoff.startswith("up")
        hit = (p.max(axis=1) >= barrier) if up else (p.min(axis=1) <= barrier)
        knocked_in = payoff.endswith("_in")
        alive = hit if knocked_in else ~hit
        x = np.where(alive, np.maximum(sign * (last - K), 0.0), 0.0)
        out["barrier"] = barrier
        out["hit_probability"] = float(hit.mean())
        out["monitoring"] = f"discrete, {steps} fixings"
    disc = df * x
    est = float(disc.mean())
    se = float(disc.std(ddof=1) / math.sqrt(n_paths))
    out |= {"price": est, "std_error": se, "ci_level_pct": 95, "ci95": [est - 1.96 * se, est + 1.96 * se]}
    return out

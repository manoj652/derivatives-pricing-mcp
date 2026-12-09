"""Cox-Ross-Rubinstein binomial tree: European or American exercise, with delta, gamma and theta read off the
tree itself (no re-pricing)."""

from __future__ import annotations

import math
from typing import Literal

from .bs import Kind, check

Style = Literal["european", "american"]


def crr(
    kind: Kind,
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    steps: int = 500,
    style: Style = "american",
) -> dict:
    check(S, K, T, sigma)
    if not 2 <= steps <= 5000:
        raise ValueError("steps must be between 2 and 5000")
    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("tree is not arbitrage-free for these inputs; use more steps")
    disc = math.exp(-r * dt)
    sign = 1.0 if kind == "call" else -1.0
    values = [max(sign * (S * u ** (steps - 2 * j) - K), 0.0) for j in range(steps + 1)]
    early = 0
    keep: dict[int, list[float]] = {}
    for n in range(steps - 1, -1, -1):
        for j in range(n + 1):
            cont = disc * (p * values[j] + (1 - p) * values[j + 1])
            if style == "american":
                ex = sign * (S * u ** (n - 2 * j) - K)
                if ex > cont:
                    cont = ex
                    early += 1
            values[j] = cont
        if n <= 2:
            keep[n] = values[: n + 1]
    v1, v2 = keep[1], keep[2]
    su, sd = S * u, S * d
    delta = (v1[0] - v1[1]) / (su - sd)
    gu = (v2[0] - v2[1]) / (S * u * u - S)
    gd = (v2[1] - v2[2]) / (S - S * d * d)
    gamma = (gu - gd) / (0.5 * (S * u * u - S * d * d))
    theta = (v2[1] - keep[0][0]) / (2 * dt)
    return {
        "price": keep[0][0],
        "delta": delta,
        "gamma": gamma,
        "theta": theta / 365,
        "steps": steps,
        "style": style,
        "early_exercise_nodes": early,
    }

"""The deterministic core against textbook values, identities and finite differences."""

import math

import pytest

from derivpx import bs, mc, pricer, trees
from derivpx.market import underlying, vol, year_fraction


def test_black_scholes_textbook():
    # Hull, Options, Futures and Other Derivatives: S=42, K=40, r=10%, sigma=20%, T=0.5
    assert bs.price("call", 42, 40, 0.5, 0.10, 0.20) == pytest.approx(4.7594, abs=1e-4)
    assert bs.price("put", 42, 40, 0.5, 0.10, 0.20) == pytest.approx(0.8086, abs=1e-4)


@pytest.mark.parametrize("q", [0.0, 0.03])
def test_put_call_parity(q):
    S, K, T, r, s = 100, 95, 0.75, 0.04, 0.3
    c, p = bs.price("call", S, K, T, r, s, q), bs.price("put", S, K, T, r, s, q)
    assert c - p == pytest.approx(S * math.exp(-q * T) - K * math.exp(-r * T), abs=1e-10)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    S, K, T, r, s, q = 100, 105, 0.6, 0.035, 0.27, 0.015
    g = bs.greeks(kind, S, K, T, r, s, q)
    h = 1e-4
    f = lambda **kw: bs.price(kind, kw.get("S", S), K, kw.get("T", T), kw.get("r", r), kw.get("s", s), q)  # noqa: E731
    assert g["delta"] == pytest.approx((f(S=S + h) - f(S=S - h)) / (2 * h), abs=1e-6)
    assert g["gamma"] == pytest.approx((f(S=S + h) - 2 * f() + f(S=S - h)) / h**2, abs=1e-4)
    assert g["vega"] == pytest.approx((f(s=s + h) - f(s=s - h)) / (2 * h) / 100, abs=1e-6)
    assert g["rho"] == pytest.approx((f(r=r + h) - f(r=r - h)) / (2 * h) / 100, abs=1e-6)
    assert g["theta"] == pytest.approx(-(f(T=T + h) - f(T=T - h)) / (2 * h) / 365, abs=1e-6)


@pytest.mark.parametrize("K", [60, 90, 100, 120, 160])
def test_implied_vol_round_trip(K):
    p = bs.price("call", 100, K, 1.0, 0.04, 0.37, 0.01)
    assert bs.implied_vol(p, "call", 100, K, 1.0, 0.04, 0.01) == pytest.approx(0.37, abs=1e-8)


def test_implied_vol_rejects_arbitrage_prices():
    with pytest.raises(ValueError, match="no-arbitrage"):
        bs.implied_vol(0.01, "call", 100, 50, 1.0, 0.04)  # below intrinsic
    with pytest.raises(ValueError, match="no-arbitrage"):
        bs.implied_vol(150, "call", 100, 50, 1.0, 0.04)  # above spot


def test_binomial_hull_american_put():
    # Hull's five-step tree: S=50, K=50, r=10%, sigma=40%, T=5 months -> 4.49
    assert trees.crr("put", 50, 50, 5 / 12, 0.10, 0.40, steps=5)["price"] == pytest.approx(4.49, abs=0.005)


def test_binomial_converges_to_black_scholes():
    S, K, T, r, s, q = 100, 110, 1.0, 0.05, 0.25, 0.02
    t = trees.crr("call", S, K, T, r, s, q, steps=2000, style="european")
    g = bs.greeks("call", S, K, T, r, s, q)
    assert t["price"] == pytest.approx(g["price"], abs=5e-3)
    assert t["delta"] == pytest.approx(g["delta"], abs=2e-3)
    assert t["gamma"] == pytest.approx(g["gamma"], abs=1e-3)


def test_american_exercise():
    S, K, T, r, s = 100, 110, 1.0, 0.06, 0.3
    am = trees.crr("put", S, K, T, r, s, steps=800)["price"]
    eu = trees.crr("put", S, K, T, r, s, steps=800, style="european")["price"]
    assert am > eu  # early exercise is worth something for a put with positive rates
    # an American call on a non-dividend stock is never exercised early
    c_am = trees.crr("call", S, K, T, r, s, steps=800)
    assert c_am["price"] == pytest.approx(bs.price("call", S, K, T, r, s), abs=1e-2)


def test_monte_carlo_european_within_three_standard_errors():
    r = mc.price("call", "european", 100, 100, 1.0, 0.04, 0.25, 0.01, n_paths=200_000, steps=1, seed=11)
    assert abs(r["price"] - bs.price("call", 100, 100, 1.0, 0.04, 0.25, 0.01)) < 3 * r["std_error"]


def test_geometric_asian_matches_closed_form():
    r = mc.price("call", "asian_geometric", 100, 100, 1.0, 0.04, 0.3, 0.0, n_paths=200_000, steps=12, seed=3)
    assert abs(r["price"] - r["closed_form"]) < 3 * r["std_error"]


def test_control_variate_reduces_error():
    r = mc.price("call", "asian", 100, 100, 1.0, 0.04, 0.3, n_paths=50_000, steps=52, seed=5)
    assert r["std_error"] < r["control_variate"]["se_without"] / 5
    assert r["price"] < bs.price("call", 100, 100, 1.0, 0.04, 0.3)  # averaging lowers the vol


def test_barrier_in_out_parity_and_seed_reproducibility():
    args = ("call", 100, 100, 1.0, 0.04, 0.3, 0.0, 130)
    k = {"n_paths": 50_000, "steps": 52, "seed": 9}
    out = mc.price(args[0], "up_and_out", *args[1:], **k)
    inn = mc.price(args[0], "up_and_in", *args[1:], **k)
    van = mc.price(args[0], "european", *args[1:7], **k)
    assert out["price"] + inn["price"] == pytest.approx(van["price"], rel=1e-9)
    assert mc.price(args[0], "up_and_out", *args[1:], **k)["price"] == out["price"]
    with pytest.raises(ValueError, match="already breached"):
        mc.price("call", "up_and_out", 100, 100, 1.0, 0.04, 0.3, barrier=90)


def test_market_surface_and_tenors():
    t, d = year_fraction("6M")
    assert d == "2027-06-09" and t == pytest.approx(182 / 365)
    u = underlying("orion")
    assert vol(u, 80, 1.0) > vol(u, 100, 1.0)  # equity skew: downside strikes richer
    with pytest.raises(ValueError):
        year_fraction("2026-01-01")
    with pytest.raises(ValueError):
        underlying("NOPE")


def test_pricer_returns_every_input():
    r = pricer.option("ORION", "call", 105, "6M")
    assert set(r["inputs"]) >= {"spot", "strike", "years", "rate", "div_yield", "vol", "expiry"}
    a = pricer.option("ORION", "put", 120, "1Y", "american")
    assert a["early_exercise_premium"] > 0 and a["model"].startswith("crr")

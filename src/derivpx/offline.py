"""OfflineBackend: a deterministic desk analyst that speaks the tool-use protocol without a model.

It understands a fixed set of question shapes (price, Greeks, implied vol, Asian and barrier options, book risk,
scenarios, hedges, the end-of-day run), calls the same tools a model would, and writes its answer only from the
numbers those tools returned. It keeps tests and CI evals free and deterministic, and is the baseline a live model
is scored against.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .backends import ModelTurn, ToolCall
from .market import UNDERLYINGS

NUM = r"(\d+(?:\.\d+)?)"
TENOR = re.compile(r"\b(\d{1,3})\s*-?\s*(months?|mo|m|years?|yrs?|y|weeks?|w|days?|d)\b", re.I)
DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
BOOK = re.compile(r"\b([A-Z]{2,5}-\d{1,3})\b")


def _tenor(q: str) -> str | None:
    m = DATE.search(q)
    if m:
        return m.group(1)
    m = TENOR.search(q)
    if m:
        return m.group(1) + m.group(2)[0].upper()
    return None


def parse_option(q: str) -> dict:
    low = q.lower()
    sym = next((s for s in UNDERLYINGS if re.search(rf"\b{s}\b", q, re.I)), None)
    kind = "put" if re.search(r"\bputs?\b", low) else "call"
    m = re.search(rf"(?:strike|struck at|k\s*=)\s*\$?{NUM}", low) or re.search(
        rf"{NUM}\s+(?:strike\s+)?(?:american\s+|european\s+)?(?:call|put)", low
    )
    out: dict[str, Any] = {"underlying": sym, "kind": kind, "strike": float(m.group(1)) if m else None}
    out["expiry"] = _tenor(q)
    p = re.search(rf"(?:price of|trading at|premium of|quoted at|costs?)\s*\$?{NUM}", low)
    if p:
        out["premium"] = float(p.group(1))
    b = re.search(rf"barrier\s*(?:at|of|=)?\s*\$?{NUM}", low)
    if b:
        out["barrier"] = float(b.group(1))
    out["style"] = "american" if "american" in low else "european"
    for name, key in (
        ("up-and-out", "up_and_out"), ("up-and-in", "up_and_in"), ("down-and-out", "down_and_out"),
        ("down-and-in", "down_and_in"), ("geometric asian", "asian_geometric"), ("asian", "asian"),
    ):  # fmt: skip
        if name in low:
            out["payoff"] = key
            break
    return out


def f4(x: float) -> str:
    return f"{x:.4f}"


def usd(x: float) -> str:
    return f"${x:,.0f}" if x >= 0 else f"-${-x:,.0f}"


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


class OfflineBackend:
    name = "offline"
    model = "offline-analyst"

    def __init__(self) -> None:
        self.phase = 0
        self.plan: str = ""
        self.ctx: dict = {}
        self.got: dict[str, tuple[dict, bool]] = {}

    def _turn(self, text: str, calls: list[tuple[str, dict]]) -> ModelTurn:
        tcs = [ToolCall(f"o{self.phase}-{i}", n, inp) for i, (n, inp) in enumerate(calls)]
        content: list[Any] = [{"type": "text", "text": text}] if text else []
        content += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in tcs]
        return ModelTurn(content, tcs, text, "tool_use" if tcs else "end_turn", self.model)

    def _collect(self, messages: list[dict]) -> list[tuple[dict, bool]]:
        last = messages[-1]["content"] if messages else []
        out = []
        if isinstance(last, list):
            for b in last:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    out.append((json.loads(b["content"]), bool(b.get("is_error"))))
        return out

    # ------------------------------------------------------------------ plan
    def _first(self, q: str) -> ModelTurn:
        low = q.lower()
        books = BOOK.findall(q)
        o = parse_option(q)
        self.ctx = {"q": q, "opt": o, "book": books[0] if books else None}
        if low.startswith("end-of-day"):
            self.plan = "eod"
            return self._turn("Reading the book.", [("book_risk", {"book": self.ctx["book"]})])
        if self.ctx["book"]:
            book = self.ctx["book"]
            if "hedge" in low:
                self.plan = "hedge"
                return self._turn("Reading the book before hedging.", [("book_risk", {"book": book})])
            shock = re.search(rf"(drops?|falls?|down|rises?|rallies|up)\s*(?:by\s*)?{NUM}\s*%", low)
            if shock and o["underlying"]:
                ds = float(shock.group(2)) * (-1 if shock.group(1).startswith(("drop", "fall", "down")) else 1)
                vm = re.search(rf"vol(?:atility)?\s*(rises?|up|jumps?|falls?|drops?|down)\s*(?:by\s*)?{NUM}", low)
                dv = 0.0
                if vm:
                    dv = float(vm.group(2)) * (-1 if vm.group(1).startswith(("fall", "drop", "down")) else 1)
                self.ctx |= {"ds": ds, "dv": dv}
                self.plan = "scenario"
                args = {"book": book, "underlying": o["underlying"], "spot_shocks_pct": [ds],
                        "vol_shocks_pts": [dv]}  # fmt: skip
                return self._turn("Revaluing the book under the shock.", [("scenario_grid", args)])
            self.plan = "risk"
            return self._turn("Reading the book's risk.", [("book_risk", {"book": book})])
        ref = {k: o[k] for k in ("underlying", "kind", "strike", "expiry")}
        if None in ref.values():
            self.plan = "unclear"
            return self._turn("I need the underlying, call or put, strike and expiry to price this.", [])
        if "payoff" in o:
            self.plan = "exotic"
            args = ref | {"payoff": o["payoff"]} | ({"barrier": o["barrier"]} if "barrier" in o else {})
            return self._turn("Pricing by Monte Carlo.", [("price_exotic", args)])
        if "premium" in o and re.search(r"implied|what vol|which vol", low):
            self.plan = "iv"
            return self._turn("Solving for implied vol.", [("implied_vol", ref | {"premium": o["premium"]})])
        self.plan = "price"
        return self._turn("Pricing the option.", [("price_option", ref | {"style": o["style"]})])

    # ------------------------------------------------------------------ answers
    def _price(self, r: dict) -> str:
        i = r["inputs"]
        s = (
            f"{i['underlying']} {i['expiry']} {i['strike']:g} {r['style']} {r['kind']}: {f4(r['price'])} per unit "
            f"({r['per_contract']:,.2f} per contract) by {r['model']}. Delta {f4(r['delta'])}, gamma "
            f"{f4(r['gamma'])}, vega {f4(r['vega'])} per vol point, theta {f4(r['theta'])} per day, rho "
            f"{f4(r['rho'])} per 1%. Inputs: spot {i['spot']:g}, vol {pct(i['vol'])} ({i['vol_source']}), rate "
            f"{pct(i['rate'])}, dividend yield {pct(i['div_yield'])}, {i['years']:.4f} years."
        )
        if "early_exercise_premium" in r:
            s += f" Early-exercise premium over European: {f4(r['early_exercise_premium'])}."
        return s

    def _iv(self, r: dict) -> str:
        i = r["inputs"]
        return (
            f"A premium of {r['premium']:g} on the {i['underlying']} {i['expiry']} {i['strike']:g} {r['kind']} "
            f"implies a vol of {pct(r['implied_vol'])}, {r['vs_surface_vol_points']:+.2f} vol points against the "
            f"surface at {pct(r['surface_vol'])} (Black-Scholes-Merton, spot {i['spot']:g})."
        )

    def _exotic(self, r: dict) -> str:
        i = r["inputs"]
        s = (
            f"{i['underlying']} {i['expiry']} {i['strike']:g} {r['payoff'].replace('_', '-')} {r['kind']}: "
            f"{f4(r['price'])} (standard error {f4(r['std_error'])}, 95% interval {f4(r['ci95'][0])} to "
            f"{f4(r['ci95'][1])}) from {r['paths']:,} antithetic GBM paths with {r['steps']} fixings, seed "
            f"{r['seed']}. The vanilla {r['kind']} is {f4(r['vanilla_bs_price'])}."
        )
        if "hit_probability" in r:
            s += f" Barrier {r['barrier']:g}, hit probability {r['hit_probability'] * 100:.1f}%."
        return s

    @staticmethod
    def _risk_lines(r: dict) -> list[str]:
        out = []
        for sym, a in r["by_underlying"].items():
            out.append(
                f"- {sym}: delta {a['delta_shares']:,.0f} shares ({usd(a['delta_usd'])}), vega "
                f"{usd(a['vega_usd'])} per vol point, theta {usd(a['theta_usd'])} per day, market value "
                f"{usd(a['market_value_usd'])}."
            )
        for b in r["breaches"]:
            out.append(
                f"- BREACH {b['underlying']} {b['metric']}: {usd(b['value'])} against a limit of {usd(b['limit'])}."
            )
        return out

    @staticmethod
    def _hedge_size(a: dict) -> int:
        return -int(round(a["delta_shares"] / 100.0)) * 100

    def create(self, *, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn:
        self.phase += 1
        if self.phase == 1:
            return self._first(messages[0]["content"])
        res = self._collect(messages)
        if not res:  # feedback (e.g. a failed grounding check) rather than tool results
            return self._turn("I could not produce an answer from the tool results; please ask the desk.", [])
        errs = [r.get("error", "") for r, e in res if e]
        if errs:
            return self._turn(f"I could not complete that: {errs[0]}", [])
        r = res[0][0] if res else {}
        book = self.ctx.get("book")
        if self.plan == "price":
            return self._turn(self._price(r), [])
        if self.plan == "iv":
            return self._turn(self._iv(r), [])
        if self.plan == "exotic":
            return self._turn(self._exotic(r), [])
        if self.plan == "risk":
            return self._turn(f"Book {book} ({r['trader']}):\n" + "\n".join(self._risk_lines(r)), [])
        if self.plan == "scenario":
            g = r["grid"][0]
            return self._turn(
                f"If {r['underlying']} moves {g['spot_shock_pct']:g}% and vol moves {g['vol_shock_pts']:+g} points, "
                f"the {r['underlying']} positions in {book} make {usd(g['pnl_usd'])} (full revaluation, sticky "
                f"strike, from a base value of {usd(r['base_market_value_usd'])}).",
                [],
            )
        if self.plan in ("hedge", "eod") and "by_underlying" in r:
            self.ctx["risk"] = r
            calls = []
            want = self.ctx["opt"].get("underlying")
            for sym, a in r["by_underlying"].items():
                breach = any(b["underlying"] == sym and b["metric"] == "delta_usd" for b in r["breaches"])
                if (self.plan == "hedge" and sym == want) or (self.plan == "eod" and breach):
                    note = f"Delta hedge for {book} {sym}: book delta {usd(a['delta_usd'])}."
                    calls.append(("propose_hedge", {"book": book, "underlying": sym,
                                                    "shares": self._hedge_size(a), "note": note}))  # fmt: skip
            if self.plan == "eod":
                for b in r["breaches"]:
                    if b["metric"] == "vega_usd":
                        note = (
                            f"{b['underlying']} vega {usd(b['value'])} per vol point is over the "
                            f"{usd(b['limit'])} limit. A share hedge cannot reduce vega; needs an options "
                            "hedge decision by the desk."
                        )
                        calls.append(("escalate", {"book": book, "note": note}))
            if calls:
                return self._turn("Acting on the book's risk within policy.", calls)
            return self._turn(f"Book {book}: nothing to hedge.\n" + "\n".join(self._risk_lines(r)), [])
        if self.plan in ("hedge", "eod"):
            lines = []
            for res_, _ in res:
                if "proposal" in res_:
                    sh = res_["shares"]
                    lines.append(
                        f"- Proposed {res_['proposal']}: {'sell' if sh < 0 else 'buy'} {abs(sh):,} shares (notional "
                        f"{usd(res_['notional_usd'])}), taking delta from {usd(res_['delta_usd_before'])} to "
                        f"{usd(res_['delta_usd_after'])}; pending head-of-desk approval."
                    )
                elif res_.get("status", "").startswith("escalated"):
                    lines.append("- Escalated the vega breach to the head of desk.")
            head = f"End-of-day risk note, book {book}:" if self.plan == "eod" else f"Hedge for {book}:"
            risk = self._risk_lines(self.ctx["risk"]) if self.plan == "eod" else []
            return self._turn("\n".join([head, *risk, *lines]), [])
        return self._turn("I need the underlying, call or put, strike and expiry to price this.", [])

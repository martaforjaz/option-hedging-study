"""NumPy path oracle and independent checks against QuantLib 1.44."""

import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import QuantLib as ql
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hedging  # noqa: E402

DAYS = 252
COLUMNS = [
    "european",
    "arithmetic",
    "geometric",
    "down_out",
    "naked",
    "five",
    "daily",
    "fees_five",
    "fees_daily",
]
STATS = (
    COLUMNS[:4]
    + ["rmse_naked", "rmse_five", "rmse_daily"]
    + COLUMNS[7:]
    + ["es_naked", "es_five", "es_daily"]
)


def philox(n, block, seed):
    """Four words for each independent path, using vector arithmetic modulo 2**32."""
    x = np.arange(n, dtype=np.uint64)
    y, z, w = block, 0, 0
    for i in range(10):
        m, nxt = x * 0xD2511F53, z * 0xCD9E8D57
        x, y, z, w = (
            (nxt >> 32) ^ y ^ ((seed + i * 0x9E3779B9) & 0xFFFFFFFF),
            nxt & 0xFFFFFFFF,
            (m >> 32) ^ w ^ ((i * 0xBB67AE85) & 0xFFFFFFFF),
            m & 0xFFFFFFFF,
        )
    return (x, y, z, w)


def normals(count, seed, anti):
    for block in range(DAYS // 4):
        words = philox(count // 2 if anti else count, block, seed)
        for a, b in ((words[0], words[1]), (words[2], words[3])):
            mag = np.sqrt(-2 * np.log((a + 0.5) * 2**-32))
            angle = (b + 0.5) * (2 * math.pi / 2**32)
            for z in (mag * np.cos(angle), mag * np.sin(angle)):
                yield np.stack([z, -z], axis=1).ravel() if anti else z


def reference(count, seed, anti=True):
    """Use spot recurrence and financed cash, independently of C++ log/discount formulas."""
    spot = np.full(count, 100.0)
    avg = np.zeros(count)
    logavg = np.zeros(count)
    live = np.ones(count, bool)
    premium, delta = hedging.price_delta(100.0, 100.0, 1.0, 0.03, 0.2)
    cash = np.full((2, count), premium - 100 * delta * (1 + hedging.FEE))
    shares = np.full((2, count), delta)
    fees = shares * 100 * hedging.FEE
    for day, z in enumerate(normals(count, seed, anti), 1):
        spot *= np.exp((0.03 - 0.02) / DAYS + 0.2 / math.sqrt(DAYS) * z)
        avg += spot
        logavg += np.log(spot)
        live &= spot > 90
        remain = 1 - day / DAYS
        target = (
            ndtr((np.log(spot / 100) + 0.05 * remain) / (0.2 * math.sqrt(remain)))
            if remain
            else 0.0
        )
        cash *= math.exp(0.03 / DAYS)
        for i, freq in enumerate((5, 1)):
            if day % freq == 0 or not remain:
                order = target - shares[i]
                cost = hedging.FEE * np.abs(order) * spot
                fees[i] += cost
                cash[i] -= order * spot + cost
                shares[i] = target
    payoff = np.maximum(spot - 100.0, 0.0)
    disc = math.exp(-0.03)
    return np.vstack(
        [
            disc * payoff,
            disc * np.maximum(avg / DAYS - 100.0, 0.0),
            disc * np.maximum(np.exp(logavg / DAYS) - 100.0, 0.0),
            disc * payoff * live,
            premium / disc - payoff,
            cash - payoff,
            fees,
        ]
    )


def summary(details):
    n = details.shape[1]
    pnl = details[4:7]
    tail = np.partition(pnl, n // 20 - 1, axis=1)[:, : n // 20]
    return np.concatenate(
        [details[:4].mean(1), np.sqrt((pnl**2).mean(1)), details[7:9].mean(1), -tail.mean(1)]
    )


def analytics():
    """Price the geometric Asian control with a 252-step equal grid in QuantLib."""
    # Each consecutive calendar day is one fixing. Rescale annual inputs to
    # make 252 such intervals exactly one model year.
    before = ql.Settings.instance().evaluationDate
    try:
        ref = ql.Date(2, 1, 2024)
        ql.Settings.instance().evaluationDate = ref
        dc = ql.Actual365Fixed()

        def rate(r):
            return ql.YieldTermStructureHandle(ql.FlatForward(ref, r * 365 / DAYS, dc))

        vol = ql.BlackVolTermStructureHandle(
            ql.BlackConstantVol(ref, ql.NullCalendar(), 0.2 * math.sqrt(365 / DAYS), dc)
        )
        process = ql.BlackScholesMertonProcess(
            ql.QuoteHandle(ql.SimpleQuote(100.0)), rate(0.0), rate(0.03), vol
        )
        payoff = ql.PlainVanillaPayoff(ql.Option.Call, 100.0)
        exercise = ql.EuropeanExercise(ref + DAYS)
        asian = ql.DiscreteAveragingAsianOption(
            ql.Average.Geometric, 1.0, 0, [ref + d for d in range(1, DAYS + 1)], payoff, exercise
        )
        asian.setPricingEngine(ql.AnalyticDiscreteGeometricAveragePriceAsianEngine(process))
        geo = asian.NPV()
        m = (0.03 - 0.02) * (DAYS + 1) / (2 * DAYS)
        var = 0.04 * (DAYS + 1) * (2 * DAYS + 1) / (6 * DAYS**2)
        d = m / math.sqrt(var)
        check = 100 * math.exp(-0.03) * (math.exp(m + var / 2) * ndtr(d + math.sqrt(var)) - ndtr(d))
        assert abs(geo - check) < 1e-10, (geo, check)
        barrier = ql.BarrierOption(ql.Barrier.DownOut, 90.0, 0.0, payoff, exercise)
        barrier.setPricingEngine(ql.AnalyticBarrierEngine(process))
        return {
            "vanilla_grid": hedging.validate(),
            "european": float(hedging.price_delta(100.0, 100.0, 1.0, 0.03, 0.2)[0]),
            "geometric": geo,
            "geometric_abs_error": abs(geo - check),
            "continuous_barrier_lower_bound": barrier.NPV(),
        }
    finally:
        ql.Settings.instance().evaluationDate = before


def check_dump(folder, n=10000, seed=123):
    assert tuple(int(v[0]) for v in philox(1, 0, 0)) == (
        0x6627E8D5,
        0xE169C58D,
        0xBC57AC4C,
        0x9B00DBD8,
    )
    baseline = reference(n, seed)
    results = {}
    for name in ("cpu", "tiled", "fp64", "mixed", "fp32", "guarded", "compact"):
        path = folder / (name + ".bin")
        if not path.exists():
            if name == "cpu":
                raise FileNotFoundError(path)
            continue
        obs = np.fromfile(path, dtype=np.float64).reshape(9, n)
        errors = np.abs(obs - baseline)
        if name in ("cpu", "tiled", "fp64"):
            np.testing.assert_allclose(obs, baseline, atol=1e-8, rtol=0)
        results[name] = {
            "max_absolute_error": dict(zip(COLUMNS, errors.max(axis=1).tolist())),
            "max_stat_error": float(np.max(np.abs(summary(obs) - summary(baseline)))),
            "knockout_payoff_class_changes": int(
                np.count_nonzero((obs[3] > 0) != (baseline[3] > 0))
            ),
        }
        detail = folder / (name + ".jsonl")
        if detail.exists():
            a = json.loads(detail.read_text().splitlines()[0])
            assert a["n"] == n and a["seed"] == seed
            np.testing.assert_allclose(a["stats"], summary(obs), atol=2e-9, rtol=0)
    return {
        "paths": n,
        "fixings": DAYS,
        "seed": seed,
        "quantlib": analytics(),
        "comparison": results,
    }


def bench(n, reps):
    reference(min(n, 2000), 123)
    for i in range(reps):
        start = perf_counter()
        stats = summary(reference(n, 50701 + i))
        elapsed = 1000 * (perf_counter() - start)
        print(
            json.dumps(
                dict(
                    engine="numpy",
                    mode="fp64",
                    n=n,
                    seed=50701 + i,
                    antithetic=1,
                    total_ms=elapsed,
                    stats=stats.tolist(),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    if sys.argv[1] == "bench":
        bench(int(sys.argv[2]), int(sys.argv[3]))
    else:
        print(json.dumps(check_dump(Path(sys.argv[1])), indent=2))

"""Estimate and freeze control slopes on a separate pilot, then score independent batches."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from reference import DAYS, analytics, reference
from scipy.special import roots_legendre
from scipy.stats import t


def barrier_quadrature(order):
    """Integrate log-spot transitions on the surviving interval at every fixing.

    Upper integration bound is 10 one-year log-volatilities above initial
    log-spot. Compare grid orders to diagnose numerical integration error.
    """
    a, b = math.log(0.9), 2.0
    x, w = roots_legendre(order)
    x = (b - a) * x / 2 + (b + a) / 2
    w *= (b - a) / 2
    s = 0.2 / math.sqrt(DAYS)

    def density(dx):
        return np.exp(-0.5 * ((dx - 0.01 / DAYS) / s) ** 2) / (math.sqrt(2 * math.pi) * s)

    transition = density(x[:, None] - x[None, :]) * w[:, None]
    # Forward density avoids compounding terminal payoff kink across iterations.
    p = density(x) * w
    for _ in range(DAYS - 2):
        p = transition @ p
    # Last fixing: call payoff is nonzero only above strike > barrier.
    from scipy.special import ndtr

    d2 = (x + 0.01 / DAYS) / s
    conditional = 100 * (np.exp(x + 0.03 / DAYS) * ndtr(d2 + s) - ndtr(d2))
    return float(math.exp(-0.03) * (p @ conditional))


def fit():
    # Independent of the evaluation batches, and fixed before sampling them.
    slopes = {}
    for paired in (0, 1):
        price = reference(100000, 40177 + paired, bool(paired))[:4]
        if paired:
            price = price.reshape(4, -1, 2).mean(axis=2)
        result = {}
        for key, dep, ctrl in [("asian", 1, 2), ("barrier", 3, 0)]:
            cov = np.cov(price[dep], price[ctrl])
            result[key] = float(cov[0, 1] / cov[1, 1])
        slopes[str(paired)] = result
    return slopes


def estimates(v):
    mean = float(np.mean(v))
    sd = float(np.std(v, ddof=1))
    half = float(t.ppf(0.975, len(v) - 1) * sd / math.sqrt(len(v)))
    return dict(mean=mean, batch_sd=sd, ci95=[mean - half, mean + half])


def assess(rows, slopes):
    analytic = analytics()
    grid = [barrier_quadrature(k) for k in (512, 768, 1024)]
    if abs(grid[2] - grid[1]) > 1e-8:
        raise ValueError("Unstable transition integral")
    if grid[2] <= analytic["continuous_barrier_lower_bound"]:
        raise ValueError("Barrier bound")
    results = {"grid_price_512_768_1024": grid, "controls": analytic, "slopes": slopes}
    for key, dep, ctrl, ref in [
        ("asian", 1, 2, analytic["geometric"]),
        ("barrier", 3, 0, analytic["european"]),
    ]:
        scores = {}
        for paired in (0, 1):
            planned = [row for row in rows if row["antithetic"] == paired]
            assert [row["seed"] for row in planned] == list(range(73300, 73364))
            assert all(row["mode"] == "fp64" and row["n"] == 100000 for row in planned)
            price = np.array([row["stats"] for row in planned])
            scores["antithetic" if paired else "plain"] = estimates(price[:, dep])
            scores["combined" if paired else "control"] = estimates(
                price[:, dep] - slopes[str(paired)][key] * (price[:, ctrl] - ref)
            )
        for metrics in scores.values():
            metrics["variance_ratio_to_plain"] = (
                metrics["batch_sd"] / scores["plain"]["batch_sd"]
            ) ** 2
        results[key] = scores
    return results


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        print(json.dumps(fit(), indent=2))
    else:
        root = Path(sys.argv[1])
        rows = [json.loads(s) for s in (root / "variance.jsonl").read_text().splitlines()]
        print(json.dumps(assess(rows, json.loads((root / "slopes.json").read_text())), indent=2))

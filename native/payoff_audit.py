"""Replay every million-path timing seed and cross-check individual barrier payoffs."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def compare(exe, records, followup=False, n=1_000_000):
    seeds = range(81571, 81592) if followup else range(50701, 50722)
    modes = (
        ("fp64", "mixed", "compact", "dual") if followup else ("fp64", "mixed", "fp32", "compact")
    )
    trials = {(a["seed"], a["mode"]): a for a in records if a["n"] == n}
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp, "paths.bin")
        for seed in seeds:
            ref = None
            row = {"seed": seed}
            for mode in modes:
                target = trials[seed, mode]
                output = subprocess.check_output(
                    [
                        str(exe),
                        "gpu",
                        mode,
                        str(n),
                        "1",
                        str(seed),
                        "1",
                        str(target["workers"]),
                        str(file),
                    ]
                )
                actual = json.loads(output)
                np.testing.assert_allclose(actual["stats"], target["stats"], rtol=0, atol=1e-9)
                # Fourth array is the discounted down-and-out call payoff.
                payoff = np.fromfile(file, dtype=np.float64, offset=3 * n * 8, count=n)
                assert len(payoff) == n and np.isfinite(payoff).all()
                if mode == "fp64":
                    ref = payoff
                    continue
                row[mode] = dict(
                    changed=int(np.count_nonzero((payoff > 0) != (ref > 0))),
                    max_abs_gap=float(np.abs(payoff - ref).max()),
                    replayed=actual["refinements"],
                )
            results.append(row)
    return dict(paths_per_seed=n, trials=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    file = "followup.jsonl" if args.followup else "gpu_runs.jsonl"
    data = [json.loads(line) for line in Path(file).read_text().splitlines()]
    print(
        json.dumps(
            compare(Path("risk_gpu").resolve(), data, args.followup), indent=2, allow_nan=False
        )
    )

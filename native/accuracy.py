"""Independent audit of full per-path outputs, including barrier discontinuities."""

import json
import sys
from pathlib import Path

import numpy as np
from reference import COLUMNS, check_dump, summary


def audit(root):
    result = check_dump(root)
    assert set(result["comparison"]) == {
        "cpu",
        "tiled",
        "fp64",
        "mixed",
        "fp32",
        "guarded",
        "compact",
    }
    n = 5_000_000

    def read(mode):
        row = json.loads((root / f"audit_{mode}.jsonl").read_text().splitlines()[0])
        assert row["mode"] == mode and row["n"] == n and row["seed"] == 99041
        values = np.memmap(root / f"audit_{mode}.bin", dtype=np.float64, mode="r", shape=(9, n))
        np.testing.assert_allclose(row["stats"], summary(values), atol=1e-8, rtol=0)
        return row, values

    truth, dp = read("fp64")
    large = {}
    for mode in ("fp32", "mixed", "guarded", "compact"):
        log, v = read(mode)
        err = np.abs(np.asarray(log["stats"]) - truth["stats"])
        changed = int(np.count_nonzero((v[3] > 0) != (dp[3] > 0)))
        large[mode] = {
            "fp64_replays": log["refinements"],
            "max_absolute_error": {
                name: float(np.max(np.abs(x - y))) for name, x, y in zip(COLUMNS, v, dp)
            },
            "max_stat_error": float(err.max()),
            "knockout_payoff_class_changes": changed,
        }
        if mode in ("guarded", "compact"):
            assert changed == 0 and 0 < log["refinements"] < n // 100
    assert large["compact"] == large["guarded"]
    result["gpu_stress"] = {"paths": n, "seed": 99041, "reference": "fp64", "comparison": large}
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))

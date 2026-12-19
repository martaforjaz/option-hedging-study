"""Summarise raw trials with repeat and parity checks. No CUDA needed for replay."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from choose import choose
from reference import STATS
from variance import assess


def load(root, name):
    return [json.loads(x) for x in (root / f"{name}.jsonl").read_text().splitlines()]


def key(row):
    return row["engine"] + "_" + row["mode"]


def timing(root):
    raw = []
    for src in ("numpy_runs", "cpu_runs", "gpu_runs"):
        raw.extend(load(root, src))
    groups = defaultdict(list)
    for row in raw:
        assert row["antithetic"] == 1
        assert np.isfinite(row["stats"]).all() and len(row["stats"]) == 12
        assert row["total_ms"] > 0
        groups[row["n"], key(row)].append(row)
    selected = {k: choose(load(root, k + "_tuning"), k) for k in ("cpu", "gpu")}
    summary = {}
    for (count, name), rows in sorted(groups.items()):
        times = np.array([a["total_ms"] for a in rows])
        n = len(rows)
        assert [a["seed"] for a in rows] == list(range(50701, 50701 + n))
        metrics = {
            "median_ms": float(np.median(times)),
            "min_ms": float(times.min()),
            "max_ms": float(times.max()),
            "repeats": n,
            "million_paths_per_s": float(count / np.median(times) / 1000),
        }
        if n >= 20:
            metrics["p95_ms"] = float(np.quantile(times, 0.95))
        if name != "numpy_fp64":
            expected = (
                selected["gpu"][rows[0]["mode"]]
                if name.startswith("gpu_")
                else selected["cpu"]["fp64"]
            )
            assert all(row["workers"] == expected for row in rows)
            metrics.update(
                workers=rows[0]["workers"],
                allocated_bytes=rows[0]["workspace_bytes"],
                median_path_ms=float(np.median([a["path_ms"] for a in rows])),
                median_summary_ms=float(np.median([a["summary_ms"] for a in rows])),
            )
        if name in ("gpu_guarded", "gpu_compact"):
            metrics["mean_refinements"] = float(np.mean([a["refinements"] for a in rows]))
        baseline = groups[count, "tiled_fp64"] if count <= 10_000_000 else groups[count, "gpu_fp64"]
        anchor = np.array([a["stats"] for a in baseline[:n]])
        stats = np.array([a["stats"] for a in rows])
        assert anchor.shape == stats.shape
        metrics["max_delta_vs_fp64"] = float(np.abs(stats - anchor).max())
        if name.endswith("fp64"):
            np.testing.assert_allclose(stats, anchor, atol=2e-8, rtol=0)
        summary.setdefault(str(count), {})[name] = metrics
    for count, reps in [(100_000, 21), (1_000_000, 21), (10_000_000, 5), (100_000_000, 3)]:
        for variant in ("gpu_fp64", "gpu_fp32", "gpu_mixed", "gpu_guarded", "gpu_compact"):
            rows = groups[count, variant]
            assert len(rows) == reps
            if count <= 10_000_000:
                cpu = "tiled_" + (
                    variant[4:] if variant not in ("gpu_guarded", "gpu_compact") else "mixed"
                )
                paired = groups[count, cpu]
                assert len(paired) == reps
                out = summary[str(count)][variant]
                out["cpu_comparison"] = cpu
                out["ratio_of_medians"] = summary[str(count)][cpu]["median_ms"] / out["median_ms"]
        for a, b in zip(groups[count, "gpu_guarded"], groups[count, "gpu_compact"]):
            assert a["refinements"] == b["refinements"]
            np.testing.assert_allclose(a["stats"], b["stats"], rtol=0, atol=1e-10)
    assert len(groups[1_000_000, "numpy_fp64"]) == 3
    assert len(groups[100_000, "numpy_fp64"]) == 5 and len(groups[1_000_000, "cpu_fp64"]) == 7
    return summary


def tune(root):
    choices = defaultdict(list)
    for src in ("cpu_tuning", "gpu_tuning"):
        for r in load(root, src):
            assert 41000 <= r["seed"] < 41007
            choices[key(r), r["workers"]].append(r["total_ms"])
    by_mode = {}
    for (k, b), v in choices.items():
        by_mode.setdefault(k, {})[str(b)] = float(np.median(v))
    return by_mode


def followup(root):
    # Contrast replay near the barrier with replay at both discontinuities.
    archive = json.loads((root / "followup_audit.json").read_text())
    rows = archive["trials"]
    seeds = list(range(81571, 81592))
    assert archive["paths_per_seed"] == 1000000 and [r["seed"] for r in rows] == seeds
    raw = load(root, "followup")
    out = {}
    for mode in ("fp64", "mixed", "compact", "dual"):
        logged = [r for r in raw if r["mode"] == mode]
        assert [r["seed"] for r in logged] == seeds
        assert all(r["n"] == 1000000 and r["workers"] == 128 and r["antithetic"] for r in logged)
        times = [r["total_ms"] for r in logged]
        out[mode] = dict(median_ms=float(np.median(times)), p95_ms=float(np.quantile(times, 0.95)))
        if mode == "fp64":
            continue
        assert [r["refinements"] for r in logged] == [r[mode]["replayed"] for r in rows]
        out[mode].update(
            changed=sum(r[mode]["changed"] for r in rows),
            replayed=sum(r[mode]["replayed"] for r in rows),
            peak=max(r[mode]["max_abs_gap"] for r in rows),
        )
    large = load(root, "dual_large")
    assert [r["seed"] for r in large] == [50701, 50702, 50703]
    assert all(r["mode"] == "dual" and r["n"] == 100000000 for r in large)
    out["dual_100M_ms"] = float(np.median([r["total_ms"] for r in large]))
    return out


def assemble(root):
    controls = assess(load(root, "variance"), json.loads((root / "slopes.json").read_text()))
    acc = json.loads((root / "accuracy.json").read_text())
    assert acc["paths"] == 10000 and acc["fixings"] == 252 and acc["seed"] == 123
    for k in ("cpu", "tiled", "fp64"):
        assert max(acc["comparison"][k]["max_absolute_error"].values()) < 1e-8
    stress = acc["gpu_stress"]
    assert stress["paths"] == 5000000 and stress["seed"] == 99041
    assert stress["comparison"]["compact"] == stress["comparison"]["guarded"]
    assert 0 < stress["comparison"]["compact"]["fp64_replays"] < stress["paths"] // 100
    assert acc["gpu_stress"]["comparison"]["guarded"]["knockout_payoff_class_changes"] == 0
    means = {}
    for row in load(root, "gpu_runs"):
        if row["n"] == 100_000_000 and row["mode"] == "fp64":
            means[str(row["seed"])] = dict(zip(STATS, row["stats"]))
    check = json.loads((root / "payoff_audit.json").read_text())
    assert check["paths_per_seed"] == 1000000
    assert [r["seed"] for r in check["trials"]] == list(range(50701, 50722))
    audit = {}
    for k in ("fp32", "mixed", "compact"):
        rows = [r[k] for r in check["trials"]]
        audit[k] = dict(
            changed=sum(r["changed"] for r in rows),
            replayed=sum(r["replayed"] for r in rows),
            peak=max(r["max_abs_gap"] for r in rows),
        )
    assert audit["compact"]["replayed"] == sum(
        r["refinements"]
        for r in load(root, "gpu_runs")
        if r["n"] == 1000000 and r["mode"] == "compact"
    )
    return {
        "payout_check_21M": audit,
        "independent_21M": followup(root),
        "timing": timing(root),
        "per_seed_100M": means,
        "variance_study": controls,
        "tuning_ms": tune(root),
    }


def verify(expected, observed):
    if isinstance(expected, dict):
        assert expected.keys() == observed.keys()
        for k in expected:
            verify(expected[k], observed[k])
    elif isinstance(expected, (list, int, float)):
        np.testing.assert_allclose(observed, expected, rtol=1e-8, atol=3e-9)
    else:
        assert expected == observed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    summary = assemble(args.root)
    path = args.root / "summary.json"
    if args.verify:
        verify(json.loads(path.read_text()), summary)
        print("PASS: trial counts, matching seeds, accuracy, price controls and timing summaries")
    else:
        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

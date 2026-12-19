"""Select worker counts on pilot seeds only. Output is ready for a shell environment."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def choose(rows, engine):
    groups = defaultdict(lambda: defaultdict(list))
    cpu = engine == "cpu"
    sizes = {8, 16, 20, 24} if cpu else {64, 128, 256, 512}
    modes = {"fp64"} if cpu else {"fp64", "fp32", "mixed", "guarded", "compact"}
    for row in rows:
        if (
            row["n"] != 1000000
            or not row["antithetic"]
            or row["engine"] != ("tiled" if cpu else "gpu")
        ):
            raise ValueError("Unexpected pilot workload")
        groups[row["mode"]][row["workers"]].append((row["seed"], row["total_ms"]))
    if groups.keys() != modes:
        raise ValueError("Missing or extra precision")
    selection = {}
    for mode, grid in groups.items():
        if grid.keys() != sizes:
            raise ValueError("Incomplete trial grid")
        for trials in grid.values():
            if [t[0] for t in trials] != list(range(41000, 41005 if cpu else 41007)):
                raise ValueError("Only frozen pilot seeds may select a configuration")
        selection[mode] = min(grid, key=lambda k: (median(t[1] for t in grid[k]), k))
    return selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["cpu", "gpu"])
    parser.add_argument("directory", type=Path, nargs="?", default=Path("."))
    args = parser.parse_args()
    records = (args.directory / (args.engine + "_tuning.jsonl")).read_text().splitlines()
    picked = choose([json.loads(line) for line in records], args.engine)
    for label, value in sorted(picked.items()):
        var = "THREADS" if args.engine == "cpu" else "BLOCK_" + label.upper()
        print(f"{var}={value}")

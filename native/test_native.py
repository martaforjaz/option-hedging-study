"""CPU-only regression suite for the common engine and the independent oracle."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from choose import choose
from reference import analytics, philox, reference, summary
from variance import barrier_quadrature

HERE = Path(__file__).resolve().parent


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sandbox = tempfile.TemporaryDirectory()
        cls.root = Path(cls.sandbox.name)
        for label, flags in [("cpu", ["-ffp-contract=off"]), ("tiled", ["-ffast-math"])]:
            subprocess.run(
                [
                    os.getenv("CXX", "g++"),
                    "-O3",
                    "-std=c++17",
                    "-fopenmp",
                    "-march=native",
                    *flags,
                    "-x",
                    "c++",
                    str(HERE / "engine.cu"),
                    "-o",
                    str(cls.root / label),
                ],
                check=True,
            )

    @classmethod
    def tearDownClass(cls):
        cls.sandbox.cleanup()

    def invoke(self, engine, n, seed, anti, workers, mode="fp64"):
        p = self.root / "paths.bin"
        out = subprocess.check_output(
            [
                str(self.root / engine),
                engine,
                mode,
                str(n),
                "1",
                str(seed),
                str(anti),
                str(workers),
                str(p),
            ]
        )
        paths = np.fromfile(p, dtype=np.float64).reshape(9, n)
        metrics = json.loads(out)["stats"]
        np.testing.assert_allclose(metrics, summary(paths), rtol=0, atol=1e-9)
        return paths

    def test_philox_and_analytics(self):
        self.assertEqual(
            tuple(int(x[0]) for x in philox(1, 0, 0)),
            (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8),
        )
        a = analytics()
        grid = barrier_quadrature(512)
        self.assertAlmostEqual(grid, barrier_quadrature(768), places=7)
        self.assertTrue(a["continuous_barrier_lower_bound"] < grid < a["european"])
        self.assertEqual(a["vanilla_grid"]["cases"], 120)

    def test_prices_pnl_fees_and_partial_tile(self):
        for anti in (0, 1):
            with self.subTest(anti=anti):
                ref = reference(1620, 912, anti)
                for engine in ("cpu", "tiled"):
                    obs = self.invoke(engine, 1620, 912, anti, 2)
                    np.testing.assert_allclose(obs, ref, atol=1e-8, rtol=0)
                    self.assertTrue(np.any((obs[3] == 0) & (obs[0] > 0)))
                    self.assertTrue((obs[3] <= obs[0]).all())
                    self.assertTrue((obs[1] >= obs[2] - 1e-11).all())
                    self.assertTrue((obs[7:] >= 0).all())

    def test_worker_invariance(self):
        for engine in ("cpu", "tiled"):
            a = self.invoke(engine, 1000, 11, 1, 1)
            b = self.invoke(engine, 1000, 11, 1, 3)
            np.testing.assert_array_equal(a, b)

    def test_mixed_modes(self):
        ref = reference(300, 7, True)
        for mode in ("mixed", "fp32"):
            paths = self.invoke("tiled", 300, 7, 1, 2, mode)
            np.testing.assert_allclose(paths, ref, rtol=0, atol=0.001)

    def test_select_by_median_on_pilot_only(self):
        rows = [
            dict(
                workers=t,
                engine="tiled",
                seed=41000 + i,
                n=1000000,
                mode="fp64",
                antithetic=1,
                total_ms=200 / t if i else 10 * t,
            )
            for t in (8, 16, 20, 24)
            for i in range(5)
        ]
        self.assertEqual(choose(rows, "cpu"), {"fp64": 24})
        with self.assertRaises(ValueError):
            choose(rows[:-1], "cpu")
        rows[0]["seed"] = 50701
        with self.assertRaises(ValueError):
            choose(rows, "cpu")

    def test_invalid(self):
        for n in ("0", "201", "100000020"):
            p = subprocess.run(
                [str(self.root / "cpu"), "cpu", "fp64", n, "1", "2", "0", "1"], capture_output=True
            )
            self.assertNotEqual(p.returncode, 0)


if __name__ == "__main__":
    unittest.main()

# A paired CPU and GPU benchmark for option risk

I wanted to know how much faster a GPU could answer a complete risk request, and which numbers would change at lower precision. A request prices four calls, manages three short-call portfolios, computes hedge costs and RMSE, then averages the worst 5% of terminal losses. Every strategy sees the same path. This is a simulation experiment. The [B3 replay](../README.md#historical-bid-and-ask-quotes) uses historical bid and ask observations and runs separately.

## Measured results

On one million paths, my optimized 20-thread C++ implementation took **90.06 ms** in FP64. The GPU took **44.27 ms** in FP64. Compact replay took **6.09 ms**, compared with **55.41 ms** on the mixed-precision CPU. Each figure is the median of 21 warm requests on the same random seeds.

![CPU and GPU times and the variation in arithmetic Asian call estimates](results/comparison.png)

### One million paths, 252 million daily updates per request

| GPU mode | CPU median (ms) | GPU median (ms) | GPU p95 (ms) | CPU / GPU | Max absolute gap vs CPU FP64 |
|---|---:|---:|---:|---:|---:|
| FP64 | 90.06 | 44.27 | 46.98 | 2.03× | 1.4e-11 |
| Mixed | 55.41 | 5.29 | 7.37 | 10.47× | 4.3e-05 |
| FP32 | 50.51 | 1.78 | 2.16 | 28.38× | 4.3e-05 |
| Guarded | 55.41 | 6.25 | 8.44 | 8.87× | 2e-06 |
| Compact | 55.41 | 6.09 | 8.48 | 9.10× | 2e-06 |

The CPU comparisons use optimized C++ at matching precision. Both replay modes use the mixed CPU as the closest available comparison, with extra verification only on the GPU. The gap is the largest absolute difference across twelve aggregate outputs and all 21 seeds. The OpenMP version that processes one path per loop iteration took 401.4 ms, and the independent Python/NumPy program took 26.43 seconds. Those reference timings use seven and three trials respectively.

### When a rounding error changes a payout

The [first individual audit](results/payoff_audit.json) replayed all 21 one-million-path timing seeds. With mixed precision alone, five paths disagreed with the FP64 reference on whether a barrier call paid anything. The largest individual price discrepancy was **42.50**, despite the small error in the aggregate. Replaying only paths near the barrier reduced that count to two. The remaining discrepancies were tiny, suggesting a second sensitive point at the strike on expiry.

I added a second check. The GPU queues the path for FP64 replay if its minimum price is within 0.001 of the barrier **or** its final price is within 0.001 of the strike. I tested this rule on [21 million fresh paths](results/followup_audit.json), using 21 seeds from 81571 to 81591. All four versions used the same 128-thread block size in this follow-up.

| Method | Positive payout disagreements vs FP64 | Largest absolute payout gap | Replayed paths | Median ms per million | p95 ms |
|---|---:|---:|---:|---:|---:|
| FP64 | Reference | — | — | 43.75 | 46.21 |
| Mixed | 10 | 30.0741 | 0 | 5.19 | 6.89 |
| Barrier check | 1 | 0.000401 | 1,632 | 6.11 | 7.74 |
| Barrier and strike checks | **0** | **0.000401** | 2,505 | **6.12** | 8.02 |

I recommend **dual** for this simulated barrier contract. It ran 7.14× as fast as the FP64 GPU reference on this follow-up and cut the worst observed payout error to less than 0.00041. Classification agreement leaves small rounding differences in payout values and does not guarantee correctness for new contracts. The extra checks are specific to these contract parameters. A [separate 100-million-path run](results/dual_large.jsonl) took a median of 502.29 ms over three seeds from the original timing schedule. [Follow-up timings](results/followup.jsonl)

### Separate checks and profiling

On [five million separate paths](results/accuracy.json) at seed 99041, ordinary mixed precision and selective replay both agreed with FP64 about whether the barrier call paid a positive amount on every path. The compact version recomputed 376 paths. The largest remaining difference on the barrier payout was 0.000508 and the largest absolute difference in the twelve aggregate statistics was 0.00000173 after rounding up. A path can cross the barrier and finish below the strike with zero payout either way. This test is limited to the sign of the payout.

The direct and compact implementations produced matching aggregates and replay counts. The compact kernel queues only the uncertain paths. It used 92.3 MB of explicit buffers at one million paths, versus 88.3 MB for the direct version.

A separate [Nsight Systems trace](results/nsight.csv) of the mixed kernel with 256 threads per block attributed 92.7% of kernel time to path generation and portfolio updates. It covers six one-million-path launches, including a warm-up. The compiler reported 66 registers per thread for direct replay and 58 for the kernel that queues IDs. The main path kernels had no register spills. Nsight Compute could not access hardware counters on this machine, so occupancy and memory throughput remain unmeasured.

### Scaling on one GPU

| Paths | Runs per mode | FP64 ms | Mixed ms | FP32 ms | Direct replay ms | Compact replay ms | Compact MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 21 | 5.20 | 1.15 | 0.76 | 2.05 | 2.04 | 9.3 |
| 1,000,000 | 21 | 44.27 | 5.29 | 1.78 | 6.25 | 6.09 | 92.3 |
| 10,000,000 | 5 | 448.92 | 51.37 | 13.38 | 60.24 | 50.95 | 921.9 |
| 100,000,000 | 3 | 4441.02 | 511.23 | 141.20 | 598.86 | 511.16 | 9,217.9 |

All times are medians. The largest batch simulated **25.2 billion daily observations** per run. Three repetitions establish feasibility at that size. They cannot establish a reliable tail latency.

### Variance reduction

| Contract | Estimator | Mean price | Batch SD | 95% interval for mean |
|---|---|---:|---:|---:|
| Asian | Plain | 5.295062 | 0.027193 | 5.288269 to 5.301854 |
| Asian | Control | 5.300062 | 0.000659 | 5.299898 to 5.300227 |
| Asian | Antithetic | 5.297499 | 0.016981 | 5.293257 to 5.301741 |
| Asian | Combined | 5.300013 | 0.000702 | 5.299837 to 5.300188 |
| Barrier | Plain | 7.960663 | 0.048041 | 7.948662 to 7.972663 |
| Barrier | Control | 7.968053 | 0.017133 | 7.963773 to 7.972333 |
| Barrier | Antithetic | 7.967692 | 0.034982 | 7.958954 to 7.976431 |
| Barrier | Combined | 7.970352 | 0.013625 | 7.966949 to 7.973756 |

For the Asian option, the geometric control alone had the smallest observed batch deviation, about 41.2 times smaller than plain sampling. Compared with plain sampling at the same number of payoff evaluations, the combined estimator reduced the standard deviation by a factor of **38.7** for the Asian call and **3.53** for the barrier call. Independent integration put the discrete barrier price at 7.969951. The intervals quantify sampling uncertainty within this model.

[Summary and per-seed values](results/summary.json) · [CPU runs](results/cpu_runs.jsonl) · [GPU runs](results/gpu_runs.jsonl) · [Variance trials](results/variance.jsonl)

## How the comparison works

The experiment uses geometric Brownian motion under the risk-neutral measure. Spot and strike start at 100. Volatility is 20%, the annual continuously compounded rate is 3%, maturity is one year and the dividend yield is zero. Each of the 252 equally spaced dates contributes one observation. The initial spot is excluded from both averages. A daily close at or below 90 knocks out the down-and-out call without rebate.

* **Prices.** The engine discounts the European, arithmetic Asian, geometric Asian and down-and-out call payoffs to time zero.
* **Hedges.** A short European call starts with its analytic premium. It is either unhedged, hedged every five sessions or hedged daily. Trades cost 5 basis points of absolute traded value including initial entry and final unwind. The engine uses discounted cash flows, then reports terminal P&L and nominal costs. The NumPy oracle independently compounds the cash account each day.
* **Risk.** For each strategy the engine computes RMSE around zero and the mean of the worst 5% of losses. All trial sizes are multiples of 20, so the tail has an integer number of observations. The GPU sorts P&L with CUB radix sort. The CPU partitions each array with `std::nth_element`. No quantile approximation is involved.
* **Common random numbers.** Each path and four-date block address one Philox4x32-10 counter. Box–Muller converts the words to normals. Adjacent antithetic paths use opposite shocks and each counts as one payoff evaluation. A zero-counter known-answer test checks the generator. The [Random123 work](https://github.com/DEShawResearch/random123) and [C++ specification proposal](https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2023/p2075r3.pdf) informed this implementation.

### Implementations

[NumPy](reference.py) works across an array of paths, multiplying spot by the next gross return. The [native implementation](paths.hpp) accumulates log returns instead. Both implementations use the original [Python pricing formula](../hedging.py) as a reference. The strict C++ build uses OpenMP across paths. The [optimized C++ version](tiled.hpp) groups 256 paths at the same date, reuses the random draws for each antithetic pair, enables SIMD and links glibc vector math through GCC fast-math. The independent oracle also checks this more aggressive build.

The [CUDA kernel](engine.cu) assigns one path to each thread and keeps the stochastic process, both live hedges and running averages in one loop. The schedule is held in constant memory. Each launch covers at most 1,048,576 paths. Reductions and sorting stay on device. Only partial sums and the optional replay count return to the host. Explicit path exports are confined to validation.

| Mode | Path and delta | Cash, fees and averages | Risk reduction |
|---|---|---|---|
| FP64 | double | double | double |
| Mixed | float | double | double |
| FP32 | float | float | double |
| Guarded | mixed plus full FP64 replay when the minimum spot is within 0.001 of 90 | double | double |
| Compact | same guard, uncertain IDs queued for a second kernel | double | double |
| Dual | compact with a second FP64 trigger at expiry | double | double |

The compact version appends IDs to a device queue, then replays only these paths in a second kernel. It allocates four extra bytes per path to bound the queue even if all paths need replay. The report checks that both implementations agree on replay counts and all twelve summary statistics.

The guard addresses a discontinuity. A small rounding error near 90 can turn a positive payoff into zero. Its tolerance is an engineering choice, with no universal guarantee. The guard reuses the original seed and path ID. FP64 is the numerical reference.

### Hardware and timing boundaries

The native runs used an Intel Core Ultra 9 285, a GeForce RTX 5090, Windows 11 with Docker Desktop and Linux containers, GCC 13.3 and CUDA 12.8.1 targeting SM 120. Python measurements used Windows and NumPy. Cross-platform Python timings provide context. The primary CPU and GPU comparison uses the same container environment.

Each native configuration warms up once and uses seeds starting at 50701. The host timer starts after allocation and ends after full synchronization, copy-back and final summary. It includes random draws, payoff and hedge updates, selection or sorting, reductions, and delivery of all twelve statistics. It excludes process startup, CUDA context initialization, allocation, optional diagnostics and validation. CUDA events separately time path generation and device aggregation. The workspace column covers explicitly allocated arrays and CUB scratch space, excluding driver and context overhead.

The reported speed ratios divide medians on identical seeds. For the primary benchmark the [selection script](choose.py) picks the lowest median time on separate seeds starting at 41000. The CPU uses its best tiled FP64 thread count across all precisions. Each GPU mode selects its own block size. The CPU and GPU implementations differ in layout, vectorization and selection algorithm. This is a comparison of implementations on one machine. Desktop activity, boost clocks, WSL scheduling and warm caches can affect timings. The report includes p95 only for configurations with at least 20 repeats. Scaling beyond ten million paths is GPU-only.

### Price controls and numerical checks

I used the analytic geometric-average call as the control variate for the arithmetic Asian call and the analytic European call as the control for the discrete barrier. The estimator is the sample payoff mean minus a fixed slope times the difference between the sampled control and its known mean. Slopes were fitted on independent 100,000-path pilots with seeds 40177 and 40178. For antithetic estimates the regression uses pair averages. The [QuantLib Asian example](https://github.com/lballabio/QuantLib/blob/master/Examples/AsianOption/AsianOption.cpp) illustrates the geometric control.

Each of 64 fresh seeds from 73300 to 73363 supplies 100,000 payoff evaluations for each estimator. The reported standard deviation measures variation across independent batches. The confidence interval for the mean uses Student's t with 63 degrees of freedom. Equal evaluation counts do not imply equal computation time.

QuantLib checks 120 analytic European price and delta pairs and the geometric Asian price. A separate Gauss–Legendre integration propagates the surviving log-price density through 251 observations and evaluates the last call payoff analytically. The integral truncates log spot relative to its initial value at 2. It is checked at 512, 768 and 1,024 nodes. The continuously monitored QuantLib barrier price supplies a lower bound, since discrete monitoring can miss crossings. See [variance.py](variance.py) and [the path audit](results/accuracy.json).

## Reproduce

Use a Linux shell with the repository as the current directory. The native steps require GCC, OpenMP, the CUDA toolkit and a compatible GPU. I built with `nvidia/cuda:12.8.1-devel-ubuntu24.04`. To use another architecture set `ARCH` before building. Allow approximately 9.3 GB of free GPU memory plus driver overhead for the largest case and at least 2 GB of temporary disk for audit exports. Use a separate directory so new runs leave the published evidence intact.

```bash
python -m pip install numpy scipy QuantLib==1.44 matplotlib
export OPENBLAS_NUM_THREADS=1
python native/test_native.py -v
src="$PWD/native"
work=$(mktemp -d)
cd "$work"
python "$src/variance.py" fit > slopes.json
bash "$src/bench.sh" build
python "$src/reference.py" bench 100000 5 > numpy_runs.jsonl
python "$src/reference.py" bench 1000000 3 >> numpy_runs.jsonl
bash "$src/bench.sh" cpu
python "$src/choose.py" cpu > cpu.env
env $(cat cpu.env) bash "$src/bench.sh" cpu-measure
bash "$src/bench.sh" gpu
python "$src/choose.py" gpu > gpu.env
env $(cat gpu.env) bash "$src/bench.sh" gpu-measure
bash "$src/bench.sh" audit
python "$src/accuracy.py" . > accuracy.json
python "$src/payoff_audit.py" > payoff_audit.json
bash "$src/bench.sh" followup
python "$src/payoff_audit.py" --followup > followup_audit.json
python "$src/report.py" .
```

To verify the checked-in evidence without CUDA, run `python native/report.py native/results --verify` from the repository root. To regenerate the figure, run `python native/plot.py`. The optional `profile` command uses Nsight Systems. The profiling run is separate from timed trials. Test seeds and summaries are in [results](results). Raw path arrays can be regenerated locally.

Design references include NVIDIA's [Monte Carlo option pricing example](https://developer.nvidia.com/blog/accelerating-python-for-exotic-option-pricing/) and [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html).

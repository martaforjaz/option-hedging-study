# Option pricing and delta hedging

## CUDA and C++ simulation

I built a Monte Carlo risk engine that prices four options, tracks three hedging strategies and measures losses in the worst 5% of paths. On an RTX 5090, one million paths with 252 observations each took **1.78 ms in FP32**, compared with **50.51 ms** on 20 CPU threads in FP32. In FP64, the GPU took 44.27 ms versus 90.06 ms on the CPU. These medians include random draws, hedge costs and risk summaries.

Precision mattered most near the barrier and strike. My mixed-precision kernel queues uncertain paths for a second pass in double precision. On **21 million new simulated paths**, this reduced the number of disagreements with FP64 about whether the barrier option paid anything **from 10 to zero**. Small differences in payout amounts remained. The dual check ran **7.14× as fast as FP64 on the same GPU** in this follow-up and scaled to 100 million paths in 502 ms in a separate test.

[Explore the benchmark, accuracy checks and reproduction steps](native/README.md) · [CUDA code](native/engine.cu) · [CPU and GPU timings](native/results/summary.json)

![GPU timings and variance reduction for Asian option pricing](native/results/comparison.png)

## Historical bid and ask quotes

How often should a short call be hedged once trading costs are included? Across 436 listed calls on the BOVA11 ETF, rebalancing every five sessions produced the lowest hedging error and expected shortfall among the four strategies tested. Its advantage over daily hedging was small and varied across years.

## Matched historical contracts

Every strategy sold the same call at the historical bid and bought it back at the ask 15 trading sessions later. Hedge purchases used the ETF ask and sales used the bid. Results are in Brazilian reais per unit of underlying exposure, equally weighted across contracts.

| Strategy | Hedging error (RMSE) | Mean loss in worst 5% | Mean spread cost |
| --- | ---: | ---: | ---: |
| Unhedged | 2.804 | 7.815 | 0.641 |
| Every five sessions | **1.320** | **4.217** | **0.686** |
| Daily | 1.345 | 4.283 | 0.700 |
| Daily check with a 0.025 delta band | 1.340 | 4.273 | 0.698 |

RMSE is the root mean square of net terminal P&L relative to zero. Expected shortfall averages the worst 5% of losses, giving fractional weight to the boundary observation. Spread cost measures execution relative to the quote midpoint on both the option and ETF legs. The P&L already includes this cost. The unhedged strategy still pays the option spread. [Contract-level outcomes](b3-contracts.csv) · [Full-precision results](b3-results.txt)

The sample spans April 2023 to December 2025, with 251 entry dates and 33 expiries. Each contract entered once, at its first eligible observation with 35–70 calendar days to expiry, strike within 5% of the ETF close, and an opening spread at most 20% of the midpoint. Delta used 63 prior daily returns and a lagged Selic rate. Cash accrued at realized overnight rates. The delta band was fixed before the B3 comparison.

## Pricing validation against QuantLib

The implementation compares a European call's Black–Scholes price and spot delta with QuantLib 1.44 BlackCalculator across 120 combinations of spot, maturity, volatility and interest rate. Maximum absolute differences were **3.55 × 10⁻¹⁴ for price** and **4.44 × 10⁻¹⁵ for delta**. For a one-year at-the-money call with spot and strike 100, volatility 20%, interest 3% and zero dividends, the price was 9.413403 and delta was 0.598706. This checks the implementation of the formula. Observed option bids and asks determine entry and exit premiums in the historical test. [Validation output and simulation](results.json)

## Interpretation and limitations

- Of 558 eligible contracts, 436 had the quotes needed for the full replay. Selection on exit quote availability may favor more liquid contracts.
- The contracts share one underlying and overlapping holding periods. The worst 5% represents roughly 22 contracts. Five-session hedging had the lowest aggregate RMSE, but the band had lower RMSE in the 2023 entry cohort.
- Historical end-of-day quotes support simulated fills. Execution assumes fractional ETF units and sufficient liquidity at the quoted price. Brokerage fees, market impact, early assignment and execution delays are excluded.
- The 15-session exit measures the cost of buying the call back before expiry. It cannot establish the best frequency for hedges held to expiry or for other markets.

## Reproduce

Install dependencies and run the pricing validation and seeded Monte Carlo simulation:

    python -m pip install numpy scipy pandas QuantLib==1.44
    python hedging.py

Download the original B3 quotation archives for [2023](https://bvmf.bmfbovespa.com.br/InstDados/SerHist/COTAHIST_A2023.ZIP), [2024](https://bvmf.bmfbovespa.com.br/InstDados/SerHist/COTAHIST_A2024.ZIP) and [2025](https://bvmf.bmfbovespa.com.br/InstDados/SerHist/COTAHIST_A2025.ZIP). Place them in a data directory under the names B3-2023.zip, B3-2024.zip and B3-2025.zip. Save the [central bank daily Selic series](https://api.bcb.gov.br/dados/serie/bcdata.sgs.11/dados?formato=json&dataInicial=01%2F01%2F2023&dataFinal=31%2F12%2F2025) in that directory as selic-2023-25.json. [B3 field definitions](https://www.b3.com.br/data/files/65/50/AD/26/29C8B51095EE46B5790D8AA8/HistoricalQuotations_B3.pdf)

    python b3_quotes.py data

The earlier [historical-index experiment](historical.py) and [chronological delta-band selection](delta_band.py) accept a [FRED NASDAQCOM CSV](https://fred.stlouisfed.org/graph/fredgraph.csv?id=NASDAQCOM). Those experiments use modeled premiums and fixed fees.

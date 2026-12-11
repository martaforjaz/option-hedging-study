"""Historical replay. Pass the FRED NASDAQCOM CSV as the first argument."""
import csv
import json
import sys
import numpy as np
from hedging import price_delta, RATE, FEE, STEPS

with open(sys.argv[1], newline='') as source:
    rows = [(r['observation_date'], float(r['NASDAQCOM'])) for r in csv.DictReader(source)
            if r['NASDAQCOM'] not in ('', '.') and r['observation_date'] <= '2025-12-31']
dates, close = zip(*rows)
close = np.array(close)
returns = np.diff(np.log(close))
# returns[k] ends on close[k+1]. For day i, last eligible return is i-2.
vol = np.full(len(close), np.nan)
for i in range(64, len(close)):
    vol[i] = np.std(returns[i-64:i-1], ddof=1) * np.sqrt(STEPS)
starts = np.array([i for i in range(64, len(close)-STEPS)
                   if dates[i][:7] != dates[i-1][:7]])
scale = 100 / close[starts]
premium, initial_delta = price_delta(100, 100, 1, RATE, vol[starts])
results = {}
for label, interval in [('unhedged', 0), ('five_sessions', 5), ('daily', 1)]:
    shares = initial_delta.copy() if interval else np.zeros(len(starts))
    fees = FEE * shares * 100
    cash = premium - shares * 100 - fees
    for day in range(1, STEPS+1):
        idx = starts + day
        spot = close[idx] * scale
        cash *= np.exp(RATE / STEPS)
        if day == STEPS:
            target = np.zeros_like(shares)
        elif interval and day % interval == 0:
            _, target = price_delta(spot, 100, 1-day/STEPS, RATE, vol[idx])
        else:
            continue
        order = target - shares
        cost = FEE * abs(order) * spot
        cash -= order * spot + cost
        fees += cost
        shares = target
    pnl = cash - np.maximum(spot-100, 0)
    losses = np.sort(-pnl)[::-1]
    n = len(losses)*0.05
    k = int(n)
    results[label] = dict(rmse=float(np.sqrt(np.mean(pnl**2))),
                          worst_5pct_mean_loss=float((losses[:k].sum()+(n-k)*losses[k])/n),
                          mean_fees=float(fees.mean()))
print(json.dumps(dict(periods=len(starts), first_start=dates[starts[0]], last_start=dates[starts[-1]],
                      last_expiry=dates[starts[-1]+STEPS], strategies=results), indent=2))

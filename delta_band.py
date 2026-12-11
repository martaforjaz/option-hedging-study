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
def replay(interval, band=0):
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
        if band and day < STEPS:
            target = np.where(np.abs(target-shares) >= band, target, shares)
        order = target - shares
        cost = FEE * abs(order) * spot
        cash -= order * spot + cost
        fees += cost
        shares = target
    pnl = cash - np.maximum(spot-100, 0)
    return pnl, fees

def metrics(pnl, fees, mask):
    pnl, fees = pnl[mask], fees[mask]
    losses = np.sort(-pnl)[::-1]
    n = len(losses) * .05
    k = int(n)
    return dict(rmse=float(np.sqrt(np.mean(pnl**2))),
                tail=float((losses[:k].sum() + (n-k)*losses[k])/n),
                fees=float(fees.mean()))

cutoff = '2010-01-01'
development = np.array([dates[i+STEPS] < cutoff for i in starts])
test = np.array([dates[i] >= cutoff for i in starts])
candidates = {}
for band in (.01, .025, .05, .075, .10, .15):
    candidates[band] = metrics(*replay(1, band), development)
winner = min(candidates, key=lambda b: candidates[b]['tail'])
strategies = {'unhedged': (0, 0), 'daily': (1, 0), 'five_sessions': (5, 0), 'band': (1, winner)}
print(json.dumps(dict(development=int(development.sum()), test=int(test.sum()), cutoff=cutoff,
                      selected_band=winner, development_scores=candidates,
                      test_results={k: metrics(*replay(*args), test) for k, args in strategies.items()}), indent=2))

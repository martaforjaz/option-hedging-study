"""Replay short BOVA11 calls using the exchange's historical best offers.
Usage: python b3_quotes.py path/to/input_directory
Inputs: B3-{2023,2024,2025}.zip and selic-2023-25.json. Outputs next to script.
"""
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr

base = Path(sys.argv[1])
out = Path(__file__).parent
etf, options = {}, {}
for year in (2023, 2024, 2025):
    with zipfile.ZipFile(base/f'B3-{year}.zip') as archive, archive.open(archive.namelist()[0]) as f:
        for row in f:
            if row[:2] != b'01' or row[12:16] != b'BOVA':
                continue
            symbol = row[12:24].strip().decode()
            market = row[24:27]
            if int(row[210:217]) != 1:
                continue
            date = pd.Timestamp(row[2:10].decode())
            bid, ask = int(row[121:134])/100, int(row[134:147])/100
            if symbol == 'BOVA11' and market == b'010':
                etf[date] = (int(row[108:121])/100, bid, ask)
            elif market == b'070' and symbol[4:5] in 'ABCDEFGHIJKL' and 0 < bid <= ask:
                expiry = pd.Timestamp(row[202:210].decode())
                strike = int(row[188:201])/100
                key = (symbol, expiry, strike)
                options.setdefault(key,{})[date] = (bid,ask)
stock = pd.DataFrame.from_dict(etf, orient='index', columns=['close','bid','ask']).sort_index()
vol = np.log(stock.close).diff().rolling(63).std().shift(1)*np.sqrt(252)
rate_rows = json.loads((base/'selic-2023-25.json').read_text())
rates = pd.Series({pd.to_datetime(r['data'],dayfirst=True):np.log1p(float(r['valor'])/100) for r in rate_rows}).sort_index()
dates = stock.index
indices = {d:i for i,d in enumerate(dates)}
# Delta uses previous available annualized rate. Cash accrues at realized overnight rates.
annual_rate = rates.reindex(dates,method='ffill').shift(1)*252
growth = np.array([1.] + [np.exp(rates[(rates.index>=a)&(rates.index<b)].sum()) for a,b in zip(dates[:-1],dates[1:])])
strategies = [('unhedged',0,0),('five_sessions',5,0),('daily',1,0),('band_025',1,.025)]
records = []
attempts = 0
for (symbol,expiry,strike), chain in options.items():
    for entry in sorted(chain):
        i = indices.get(entry)
        if i is None or i < 64 or i+15 >= len(dates):
            continue
        days_left = (expiry-entry).days
        opening_bid, opening_ask = chain[entry]
        if not (35 <= days_left <= 70 and .95 <= strike/stock.close.iloc[i] <= 1.05):
            continue
        if opening_ask-opening_bid > .2*(opening_bid+opening_ask)/2:
            continue
        attempts += 1
        exit_date = dates[i+15]
        path = stock.iloc[i:i+16]
        if exit_date not in chain or not ((path.bid > 0) & (path.ask >= path.bid)).all():
            break
        exit_bid, exit_ask = chain[exit_date]
        for name, interval, band in strategies:
            cash, shares = opening_bid, 0.
            cost = (opening_ask-opening_bid + exit_ask-exit_bid)/2
            for j,(date,close,bid,ask) in enumerate(path.itertuples()):
                if j:
                    cash *= growth[i+j]
                mid = (bid+ask)/2
                if j == 15:
                    target = 0.
                elif interval and j % interval == 0:
                    t = (expiry-date).days/365
                    sig = vol.iloc[i+j]
                    target = ndtr((np.log(mid/strike)+(annual_rate.iloc[i+j]+sig**2/2)*t)/(sig*np.sqrt(t)))
                    if abs(target-shares)<band:
                        target = shares
                else:
                    continue
                order = target-shares
                cash -= order*(ask if order>0 else bid)
                cost += abs(order)*(ask-bid)/2
                shares = target
            records.append(dict(symbol=symbol,entry=entry.date(),exit=exit_date.date(),expiry=expiry.date(),
                                strike=strike,strategy=name,pnl=cash-exit_ask,cost=cost))
        break
trades = pd.DataFrame(records)
trades.to_csv(out/'b3-contracts.csv',index=False)
print('eligible',attempts,'included',len(trades)//4,'entry_dates',trades.entry.nunique(),'expiries',trades.expiry.nunique(),
      'first',trades.entry.min(),'last_exit',trades.exit.max())
assert trades.groupby('strategy').size().nunique()==1 and np.isfinite(trades[['pnl','cost']]).all().all()
for label,group in trades.groupby('strategy'):
    losses=np.sort(-group.pnl)[::-1]
    n=len(losses)*.05
    k=int(n)
    tail=(losses[:k].sum()+(n-k)*losses[k])/n
    print(label,'RMSE',np.sqrt(np.mean(losses**2)),'ES95',tail,'cost',group.cost.mean())


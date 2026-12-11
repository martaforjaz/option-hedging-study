"""European short-call hedging experiment. Run with Python, numpy, scipy, QuantLib."""
import json
from itertools import product
import numpy as np
from scipy.special import ndtr
import QuantLib as ql

STRIKE = 100.
RATE = .03
VOL = .20
STEPS = 252
PATHS = 100_000
FEE = .0005
SEED = 20261211


def price_delta(spot, strike, years, rate, vol):
    deviation = vol * np.sqrt(years)
    d1 = (np.log(spot / strike) + rate * years) / deviation + deviation / 2
    delta = ndtr(d1)
    return spot * delta - strike * np.exp(-rate * years) * ndtr(d1 - deviation), delta


def validate():
    maxima = np.zeros(2)
    cases = 0
    for spot, days, vol, rate in product((70., 90., 100., 110., 130.), (1, 30, 180, 365), (.10, .20, .45), (0., RATE)):
        years = days / 365
        discount = np.exp(-rate * years)
        calc = ql.BlackCalculator(ql.PlainVanillaPayoff(ql.Option.Call, STRIKE),
                                  spot / discount, vol * np.sqrt(years), discount)
        diff = np.abs(np.array(price_delta(spot, STRIKE, years, rate, vol))
                      - [calc.value(), calc.delta(spot)])
        maxima = np.maximum(maxima, diff)
        cases += 1
    assert max(maxima) < 1e-10, maxima
    return dict(cases=cases, max_price_error=maxima[0], max_delta_error=maxima[1])


class Portfolio:
    def __init__(self, premium, interval):
        self.interval = interval
        self.cash = np.full(PATHS, premium)
        self.shares = np.zeros(PATHS)
        self.fees = np.zeros(PATHS)

    def trade(self, target, spot):
        order = target - self.shares
        cost = FEE * np.abs(order) * spot
        self.cash -= order * spot + cost
        self.fees += cost
        self.shares = target


def simulate():
    rng = np.random.default_rng(SEED)
    spot = np.full(PATHS, STRIKE)
    premium, delta = price_delta(STRIKE, STRIKE, 1., RATE, VOL)
    books = {name: Portfolio(premium, interval) for name, interval in
             [('unhedged', 0), ('every_5_sessions', 5), ('daily', 1)]}
    for book in books.values():
        if book.interval:
            book.trade(delta, spot)
    for day in range(1, STEPS + 1):
        spot *= np.exp((RATE - VOL**2 / 2) / STEPS
                       + VOL / np.sqrt(STEPS) * rng.standard_normal(PATHS))
        if day < STEPS:
            _, delta = price_delta(spot, STRIKE, 1 - day / STEPS, RATE, VOL)
        for book in books.values():
            book.cash *= np.exp(RATE / STEPS)
            if day == STEPS:
                book.trade(0., spot)
            elif book.interval and day % book.interval == 0:
                book.trade(delta, spot)
    payoff = np.maximum(spot - STRIKE, 0)
    results = {}
    for name, book in books.items():
        pnl = book.cash - payoff
        losses = -pnl
        tail = PATHS // 20
        results[name] = dict(rmse=np.sqrt(np.mean(pnl**2)), mean_absolute_error=np.mean(np.abs(pnl)),
                             worst_5pct_mean_loss=np.mean(np.partition(losses, -tail)[-tail:]),
                             mean_fees=np.mean(book.fees), mean_pnl=np.mean(pnl))
    return dict(price=premium, delta=price_delta(STRIKE, STRIKE, 1., RATE, VOL)[1],
                paths=PATHS, seed=SEED, quantlib=ql.__version__, validation=validate(), strategies=results)


if __name__ == '__main__':
    print(json.dumps(simulate(), indent=2))

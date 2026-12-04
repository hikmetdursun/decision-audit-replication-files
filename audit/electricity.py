"""Day-ahead electricity purchasing: worst-case regret of an order and the guaranteed saving of the nearest revision.

For each client the purchase for day d is an order q >= 0 under a piecewise-linear imbalance penalty with unit costs a (excess)
and b (shortfall). Demand is mean + error, where the error has the empirical law of the training residuals. The admitted
demand models share that residual law and differ only in their mean, which lies in an interval around the fitted mean whose
half-width is set by a training-loss budget. Because the residual law is common, the worst case over the interval is attained
at one of its two ends, and the order that is optimal under each admitted mean lies between the optimal orders at the ends.

Quantities for one client-day, all divided by B, the fitted model's minimum expected penalty:
  W  worst-case regret of the order over the admitted means;
  G  guaranteed expected saving of the nearest revision, which projects the order onto the interval of model-optimal orders
     (zero when the order already lies in that interval).
An order is flagged when W exceeds the regret tolerance, and revised by the selective rule when G exceeds the improvement
threshold.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linprog

FIT_START, FIT_END = '2012-01-15', '2013-12-31'
EVAL_START, EVAL_END = '2014-01-01', '2014-12-31'
ELIGIBILITY = ('2012-01-01', '2013-12-31')      # every daily total in this window must be positive
A_COST, B_COST = 1.0, 3.0                        # unit costs of excess and shortfall
ETA = 0.01                                       # training-loss budget for the admitted means
TAU = 0.05                                       # regret tolerance and improvement threshold
EPS = 1e-9                                       # explicit floating-point margin of the threshold tests


class Empirical:
    """Expected imbalance penalty h(s) = a E(s - e)+ + b E(e - s)+ over a fixed finite residual law."""

    def __init__(self, resid):
        self.r = np.sort(np.asarray(resid, float)); self.n = len(self.r)
        self.cs = np.concatenate([[0.0], np.cumsum(self.r)]); self.total = self.cs[-1]

    def h(self, s, a, b):
        s = np.atleast_1d(np.asarray(s, float))
        k = np.searchsorted(self.r, s, side='right')            # number of residuals <= s
        below = self.cs[k]; above = self.total - below
        excess = a * (s * k - below) / self.n
        short = b * (above - s * (self.n - k)) / self.n
        return excess + short

    def quantile_lower(self, alpha):
        """Smallest residual r with empirical CDF F(r) >= alpha."""
        k = int(np.ceil(alpha * self.n)) - 1
        return self.r[min(max(k, 0), self.n - 1)]


def quantile_regression(X, y, alpha):
    """Linear quantile regression as a linear program (HiGHS): min sum alpha u + (1 - alpha) v, X beta + u - v = y, u, v >= 0.
    When the program has several optima the rule uses the solution HiGHS returns with these options."""
    n, p = X.shape
    c = np.concatenate([np.zeros(p), alpha * np.ones(n), (1 - alpha) * np.ones(n)])
    A_eq = np.hstack([X, np.eye(n), -np.eye(n)])
    bounds = [(None, None)] * p + [(0, None)] * (2 * n)
    res = linprog(c, A_eq=A_eq, b_eq=y, bounds=bounds, method='highs', options={'presolve': True})
    if res.status != 0:
        raise RuntimeError('quantile regression failed')
    return res.x[:p]


def features(y):
    """Features for target day d from loads observed through d - 1: intercept, lag 1, lag 7, weekend indicator."""
    df = pd.DataFrame({'y': y})
    f = pd.DataFrame(index=df.index); f['one'] = 1.0
    f['lag1'] = df.y.shift(1); f['lag7'] = df.y.shift(7)
    f['weekend'] = (f.index.dayofweek >= 5).astype(float)
    cols = ['one', 'lag1', 'lag7', 'weekend']
    f['target'] = df.y
    return f[cols + ['target']].dropna(), cols


def eligible_clients(daily):
    lo, hi = ELIGIBILITY
    return sorted(daily.columns[(daily.loc[lo:hi] > 0).all(axis=0)])


def client_days(y, client):
    """All decision quantities of one client over the evaluation year. Returns a data frame with one row per day."""
    f, cols = features(y)
    fit = f.loc[FIT_START:FIT_END]; ev = f.loc[EVAL_START:EVAL_END]
    X = fit[cols].values; yy = fit.target.values; Xe = ev[cols].values; ye = ev.target.values
    cn = np.sqrt((X ** 2).sum(0)); U, sv, Vt = np.linalg.svd(X / cn, full_matrices=False)   # column-scaled least squares
    if (sv[0] / sv[-1]) ** 2 > 1e12:
        raise RuntimeError(f'{client}: rank deficient')
    beta0 = (Vt.T @ ((U.T @ yy) / sv)) / cn
    resid = yy - X @ beta0; S = float(resid @ resid)
    emp = Empirical(resid)
    G_ = ((Xe / cn) @ Vt.T) / sv
    m = Xe @ beta0                                   # fitted mean demand
    lev = (G_ ** 2).sum(1)                           # leverage x' (X'X)^{-1} x of each evaluation day
    a, b = A_COST, B_COST
    # Newsvendor quantile of the residual law. The study's 717 training residuals make 717 x 3/4 nonintegral, so this quantile
    # is unique and the same value serves both ends of the interval of optimal orders. A sample whose size times the fractile
    # is an integer has a flat optimum, and an implementation for such samples must use the whole set of optimal orders.
    sstar = emp.quantile_lower(b / (a + b))
    q_learned = np.maximum(0.0, Xe @ quantile_regression(X, yy, b / (a + b)))
    q_plugin = np.maximum(0.0, m + sstar)
    B = emp.h(q_plugin - m, a, b)                    # the fitted model's minimum expected penalty
    r = np.sqrt(ETA * S * lev); lo, hi = m - r, m + r   # admitted means
    opt = lambda mu: np.maximum(0.0, mu + sstar)
    R = lambda q, mu: emp.h(q - mu, a, b) - emp.h(opt(mu) - mu, a, b)
    Rlo, Rhi = R(q_learned, lo), R(q_learned, hi)
    order_low, order_high = opt(lo), opt(hi)          # the interval of model-optimal orders
    inside = (q_learned >= order_low) & (q_learned <= order_high)
    W = np.maximum(Rlo, Rhi) / B
    G = np.where(inside, 0.0, np.minimum(Rlo, Rhi) / B)
    return pd.DataFrame(dict(date=[str(d.date()) for d in ev.index], client=client, load=ye, mean=m, mean_low=lo, mean_high=hi,
                             order_learned=q_learned, order_plugin=q_plugin, order_low=order_low, order_high=order_high,
                             worst_regret=W, guaranteed_saving=G))


def policies(df):
    """Orders of the four rules compared in the replay, and the flags that define them."""
    q = df.order_learned.to_numpy()
    project = np.clip(q, df.order_low.to_numpy(), df.order_high.to_numpy())
    warning = df.worst_regret.to_numpy() > TAU + EPS
    material = warning & (df.guaranteed_saving.to_numpy() > TAU + EPS)
    positive = warning & (df.guaranteed_saving.to_numpy() > EPS)
    orders = {'keep': q, 'project_5': np.where(material, project, q), 'project_positive': np.where(positive, project, q),
              'plugin_warning': np.where(warning, df.order_plugin.to_numpy(), q)}
    return orders, dict(warning=warning, material=material, positive=positive,
                        inside=warning & (q >= df.order_low.to_numpy()) & (q <= df.order_high.to_numpy()))


def penalty(order, load):
    return A_COST * np.maximum(order - load, 0.0) + B_COST * np.maximum(load - order, 0.0)


def daily_costs(df):
    """Mean realized penalty per day over clients for each rule, and the number of changed orders per day."""
    orders, _ = policies(df); q = orders['keep']; load = df.load.to_numpy()
    by_day = pd.DataFrame({'date': df.date.to_numpy()})
    for name, order in orders.items():
        by_day[name] = penalty(order, load)
        by_day[name + '_changes'] = (np.abs(order - q) > 1e-8 * np.maximum(1.0, np.abs(q))).astype(int)
    agg = {name: 'mean' for name in orders}; agg.update({name + '_changes': 'sum' for name in orders})
    return by_day.groupby('date', sort=True).agg(agg).reset_index()


def paired_interval(differences, block_length=28, seed=20261111, draws=2000, circular=False):
    """95% percentile interval of the mean daily difference from a block bootstrap of the day axis. Each draw moves all
    clients together, because the input is already the mean over clients. The random stream draws the block starts for
    14-, 28- and 56-day blocks in that order, so each length reproduces the same intervals however it is called.
    Moving blocks (the primary analysis) start at any of the n - L + 1 positions. Circular blocks (the sensitivity analysis)
    start at any of the n days and wrap from 31 December to 1 January, so every day has the same expected weight. Each
    scheme starts its own random stream from the same seed."""
    rng = np.random.default_rng(seed)
    n = len(differences); data = np.r_[differences, differences] if circular else np.asarray(differences, float)
    prefix = np.r_[0.0, np.cumsum(data)]
    for length in (14, 28, 56):
        full, extra = divmod(n, length)
        starts = rng.choice(n if circular else n - length + 1, size=(draws, full + bool(extra)), replace=True)
        if length == block_length:
            sums = (prefix[starts[:, :full] + length] - prefix[starts[:, :full]]).sum(axis=1)
            if extra:
                sums += prefix[starts[:, full] + extra] - prefix[starts[:, full]]
            return np.percentile(sums / n, [2.5, 97.5])
    raise ValueError('block length must be 14, 28 or 56')

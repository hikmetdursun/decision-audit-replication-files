"""50-channel budget review: the geographic design and the audit of one capped transfer.

Money is in units of the saturation scale. The incumbent budget a repeats the preceding 13 weeks' spending shares. A feasible
move z keeps the total, transfers at most 10% of it and keeps every channel between one half and one and a half times its
starting spend. The common gain of z is the smallest, over the admitted coefficient vectors beta, of
(J_beta(z) - J_beta(a)) / V(beta), with J_beta(x) = beta' log(1 + x) and V(beta) the optimum of J_beta over the whole budget
simplex. Each baseline specification admits the nonnegative coefficients inside its joint F region (an ellipsoid).

The audit returns a lower bound on the common gain of one proposed transfer (a support-function test over every region) and
an upper bound on the best common gain of any capped transfer: for each admitted model beta in a finite list (each region's
anchor and the selected fit when it is admitted), with t_beta the capped allocation computed for beta,
    G <= [J_beta(t_beta) - J_beta(a) + max(0, max_{z in Z(a)} grad J_beta(t_beta)'(z - t_beta))] / V(beta),
by concavity of J_beta, and the minimum over the list is reported with a small numerical cushion.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import nnls
from scipy.stats import f as f_law
from .marketing import generate_data

N, T, TRAIN = 50, 156, 125                  # channels, weeks, training weeks
S, MONEY = 100.0, 500.0 * 50 / 3
TOTAL = MONEY / S                           # total budget in saturation units
SPECS = ['FE', 'trend', 'harm1', 'harm2', 'harm3', 'quadratic']
GMAX = 500                                  # locations generated per seed
TURNOVER, BUFFER = 0.10, 2e-9
STEPS = np.array([0.0625, 0.125, 0.25, 0.5, 0.75, 1.0])


# ---------------------------------------------------------------- allocation primitives
def waterfill(beta, budget):
    ordered = np.sort(beta)[::-1]
    prices = np.cumsum(ordered) / (budget + np.arange(1, len(beta) + 1))
    price = prices[np.flatnonzero(ordered > prices)[-1]]
    return np.maximum(beta / price - 1.0, 0.0), price


def clipped_fill(beta, lower, upper, total):
    """Water filling with box constraints, including zero coefficients."""
    lower, upper = np.broadcast_arrays(np.asarray(lower, float), np.asarray(upper, float))
    if total <= lower.sum() + 1e-13:
        return lower.copy()
    if total >= upper.sum() - 1e-13:
        return upper.copy()
    positive = beta > 0
    at_zero = np.where(positive, upper, lower)
    if at_zero.sum() <= total:
        room = (upper - lower) * ~positive
        if room.sum() > 0:
            at_zero = at_zero + (total - at_zero.sum()) * room / room.sum()
        return at_zero
    lo, hi = 0.0, float(np.max(beta / (1 + lower)))
    for _ in range(48):
        mid = (lo + hi) * 0.5
        if np.clip(beta / mid - 1.0, lower, upper).sum() > total:
            lo = mid
        else:
            hi = mid
    return np.clip(beta / hi - 1.0, lower, upper)


def capped_best(beta, old):
    """Allocation for beta under the per-channel caps and the 10% turnover limit."""
    total = old.sum(); lo, hi = 0.5 * old, 1.5 * old
    proposal = clipped_fill(beta, lo, hi, total)
    if np.maximum(proposal - old, 0).sum() <= TURNOVER * total:
        return proposal
    bought = clipped_fill(beta, old, hi, total * (1 + TURNOVER)) - old
    sold = old - clipped_fill(beta, lo, old, total * (1 - TURNOVER))
    return old + bought - sold


def linear_best(gradient, old):
    """Maximizer of a linear function over the capped transfers: move spend from the lowest to the highest gradients."""
    order = np.argsort(gradient, kind='stable')
    selling, buying = 0, len(old) - 1
    room = 0.5 * old.copy(); step = old.copy(); left = TURNOVER * old.sum()
    while left > 1e-12 and selling < buying:
        a, b = order[selling], order[buying]
        if gradient[b] <= gradient[a]:
            break
        move = min(room[a], room[b], left)
        step[a] -= move; step[b] += move; room[[a, b]] -= move; left -= move
        if room[a] < 1e-12: selling += 1
        if room[b] < 1e-12: buying -= 1
    return step


def dual_value(beta, price):
    out = np.zeros_like(beta); mask = beta > price
    out[mask] = beta[mask] * np.log(beta[mask] / price) - beta[mask] + price
    return out


# ---------------------------------------------------------------- regions and the audit
@dataclass
class Region:
    name: str
    center: np.ndarray
    F: np.ndarray        # ellipsoid points are center + F' u with ||u|| <= 1
    L: np.ndarray        # ||L (b - center)|| <= 1
    anchor: np.ndarray
    slope: np.ndarray
    intercept: float
    denominator: float
    kvec: np.ndarray
    root_coef: float


def region(name, center, L, anchor, total):
    """Region with an affine upper bound k0 + k'beta on V(beta) (chords of the convex dual function)."""
    F = solve_triangular(L.T, np.eye(len(center)), lower=True)
    widths = np.linalg.norm(F, axis=0)
    lower = np.maximum(center - widths, 0); upper = np.maximum(center + widths, 0)
    _, price = waterfill(anchor, total)
    val_lo, val_hi = dual_value(lower, price), dual_value(upper, price)
    width = upper - lower
    slope = np.divide(val_hi - val_lo, width, out=np.zeros_like(width), where=width > 0)
    intercept = price * total + np.sum(val_lo - slope * lower)
    denominator = intercept + center @ slope; kvec = F @ slope
    return Region(name, center, F, L, anchor, slope, float(intercept), float(denominator), kvec, float(denominator ** 2 - kvec @ kvec))


class Envelope:
    def __init__(self, regions, old):
        self.regions = regions; self.old = old; self.features = np.log1p(old)

    def fixed_lower(self, plans):
        """Score candidate plans by the support test over every region, and return (scores, regions).

        Each plan's score is its smallest regional score, and regions[i] is a region that attains it. Where k0 + k'c exceeds
        ||Fk|| by more than 1e-9, the regional score is the root of the test's left-hand side, which can be negative. Otherwise
        it is the largest gain in [0, 1] that bisection finds passing, and 0 when none passes, even if the test fails at 0.
        A score of zero or less therefore gives no guarantee: the plan may lose under an admitted model. audit() subtracts
        BUFFER from the best score, keeps the incumbent when nothing positive remains, and otherwise checks the selected
        plan with margin() in every region before it reports the result as a lower bound on the common gain.
        """
        delta = np.log1p(plans) - self.features; scores = []
        for r in self.regions:
            num = delta @ r.center; fd = delta @ r.F.T
            if r.denominator - np.linalg.norm(r.kvec) <= 1e-9:
                low = np.zeros(len(num)); high = np.ones(len(num))
                for _ in range(36):
                    mid = 0.5 * (low + high)
                    ok = num - mid * r.denominator - np.linalg.norm(fd - mid[:, None] * r.kvec, axis=1) >= 0
                    low, high = np.where(ok, mid, low), np.where(ok, high, mid)
                scores.append(low); continue
            base = num / r.denominator; h = fd - base[:, None] * r.kvec; cross = h @ r.kvec
            discr = cross ** 2 + r.root_coef * np.sum(h * h, axis=1)
            scores.append(base - (cross + np.sqrt(discr)) / r.root_coef)
        scores = np.asarray(scores)
        return np.min(scores, axis=0), np.argmin(scores, axis=0)

    def supporting_gradient(self, plan, value, idx):
        r = self.regions[idx]
        residual = r.F @ (np.log1p(plan) - self.features - value * r.slope); norm = np.linalg.norm(residual)
        beta = r.center if norm <= 1e-14 else r.center - r.F.T @ (residual / norm)
        return beta / (1.0 + plan)

    def margin(self, plan, level):
        delta = np.log1p(plan) - self.features
        return min(float(r.center @ (delta - level * r.slope) - level * r.intercept - np.linalg.norm(r.F @ (delta - level * r.slope))) for r in self.regions)


def feasible_model(beta, r):
    return np.min(beta) >= -1e-12 and np.linalg.norm(r.L @ (beta - r.center)) <= 1.0 - 1e-10


def audit(regions, old, selected, nominal):
    """Lower bound on the common gain of the best plan found and upper bound on the best common gain of any capped move."""
    if not regions:
        return old.copy(), dict(lb=0.0, ub=None, status='empty')
    if any(np.linalg.norm(r.L @ r.center) <= 1.0 + 1e-10 for r in regions):
        return old.copy(), dict(lb=0.0, ub=None, status='zero_in_class')
    env = Envelope(regions, old); scale = np.log1p(old)
    anchors = [(r.anchor, capped_best(r.anchor, old)) for r in regions]
    if any(feasible_model(selected, r) for r in regions):
        anchors.append((selected, nominal))
    upper_bounds = []
    for b, target in anchors:                       # the displayed upper bound, one term per admitted model
        gradient = b / (1 + target)
        remainder = max(0.0, gradient @ (linear_best(gradient, old) - target))
        upper_bounds.append((b @ (np.log1p(target) - scale) + remainder) / (b @ np.log1p(waterfill(b, old.sum())[0])))
    upper = min(upper_bounds)
    pooled = np.mean([b / (b @ scale) for b, _ in anchors], axis=0)
    targets = [nominal, capped_best(pooled, old)] + [t for _, t in anchors]
    plans = np.vstack([old] + [old + STEPS[:, None] * (t - old) for t in targets])
    scores, indices = env.fixed_lower(plans)
    k = int(np.argmax(scores)); best = plans[k]; value, idx = scores[k], indices[k]
    for _ in range(8):
        grad = env.supporting_gradient(best, value, idx)
        group = best + STEPS[:, None] * (linear_best(grad, old) - best)
        scores, indices = env.fixed_lower(group)
        k = int(np.argmax(scores))
        if scores[k] <= value + 1e-10: break
        best, value, idx = group[k], scores[k], indices[k]
    lb = max(0.0, float(value) - BUFFER)
    if lb == 0: best = old.copy()
    if lb > 0 and env.margin(best, lb) < -1e-10: raise ValueError('the gain did not pass the direct support test')
    if lb > upper + 1e-8: raise ValueError('lower bound above an upper bound')
    return best, dict(lb=lb, ub=float(max(0, upper) + BUFFER), status='ok')


def state(result, threshold):
    if result['status'] != 'ok': return result['status']
    if result['lb'] > threshold: return 'switch'
    if result['ub'] <= threshold: return 'ruled_out'
    return 'undetermined'


# ---------------------------------------------------------------- the geographic design
def data_for(seed):
    """Panel of 500 locations for one seed: ten randomly chosen legacy channels, productivity unrelated to the inherited
    shares or proportional to them ('justified'), a hidden baseline and a noisy external measure of it."""
    ix = np.random.default_rng([seed, 97]).permutation(N)[:10]
    legacy = np.zeros(N, dtype=bool); legacy[ix] = True
    design = np.where(legacy, .6 / 10, .4 / 40)
    nu = np.log(design * np.exp(np.linspace(5., 4.6, N)).sum())
    unrelated = np.linspace(.15, .55, N)[np.random.default_rng([seed, 253]).permutation(N)] * 3 / N
    justified = 1 + TOTAL * design; justified *= 1.05 / justified.sum()
    d = generate_data(U=GMAX, T=T, J=N, d=.6, P=52, alpha_true=unrelated, lam=.9, phi=.3, delta=1., gamma_season=.3, sigma_eps=.06,
                      sigma_eta=.05, sigma_xi=.8, nu=nu, s=S, rng=np.random.default_rng(seed))
    x = np.ascontiguousarray(np.moveaxis(np.log1p(d['Adstock'] / S), 0, -1))
    other = d['Y'] - x @ unrelated
    noise = np.random.default_rng([seed, 3089]).normal(0, .20, (GMAX, T))
    tail = d['X_spend'][:, :, -13:].sum(axis=2)
    return legacy, x, other, d['Baseline'], noise, tail, unrelated, justified


def time_basis(k):
    t = np.arange(T); cols = []
    if k >= 1: cols.append(t / T)
    if k == 5: cols.append((t / T) ** 2)
    for h in range(1, min(3, max(0, k - 1)) + 1):
        cols.extend([np.sin(2 * np.pi * h * t / 52), np.cos(2 * np.pi * h * t / 52)])
    return np.column_stack(cols) if cols else np.zeros((T, 0))


def geometry(x):
    g = x.shape[0]; tr = np.ascontiguousarray(x[:, :TRAIN]); xmean = tr.mean(axis=1); ctr = tr - xmean[:, None, :]
    cov = ctr.reshape(-1, N).T @ ctr.reshape(-1, N); time_tot = ctr.sum(axis=0)
    rho = .001; eps = TRAIN * rho / (TRAIN + rho); H0r = cov + eps * xmean.T @ xmean; defs = []
    for k in range(6):
        z = time_basis(k); zmean = z[:TRAIN].mean(axis=0); zc = z[:TRAIN] - zmean
        Szz = g * zc.T @ zc; Szx = zc.T @ time_tot
        inv = np.linalg.inv(Szz) if k else Szz
        H = cov - Szx.T @ inv @ Szx
        Szr = Szz + g * eps * np.outer(zmean, zmean) + rho * np.eye(len(zmean))
        invr = np.linalg.inv(Szr) if k else Szr
        cross = Szx + eps * np.outer(zmean, xmean.sum(axis=0))
        Hr = H0r + rho * np.eye(N) - cross.T @ invr @ cross
        L = np.linalg.cholesky((H + H.T) * .5).T; Lr = np.linalg.cholesky((Hr + Hr.T) * .5).T
        df = g * TRAIN - g - len(zmean) - N
        defs.append((z, zc, zmean, inv, Szx, invr, cross, L, Lr, N * f_law.ppf(.95, N, df) / df))
    return xmean, ctr, defs


def compact_fit(x, y, geo):
    """Regions of the six specifications (location intercepts eliminated) and the selected ridge fit."""
    xmean, xc, defs = geo
    yt = y[:, :TRAIN]; ymean = yt.mean(axis=1); yc = yt - ymean[:, None]
    gbase = xc.reshape(-1, N).T @ yc.ravel(); ytime = yc.sum(axis=0)
    rho = .001; eps = TRAIN * rho / (TRAIN + rho); gridge = gbase + eps * xmean.T @ ymean
    regs, losses, fits = [], [], []
    for name, d in zip(SPECS, defs):
        z, zc, zmean, inv, Szx, invr, cross, L, Lr, factor = d
        zy = zc.T @ ytime; gprof = gbase - Szx.T @ inv @ zy
        rhs = solve_triangular(L.T, gprof, lower=True); center = solve_triangular(L, rhs)
        anchor = center if center.min() >= 0 else nnls(L, rhs, maxiter=1000)[0]
        gam = inv @ (zy - Szx @ center)
        resid = yc - xc @ center - (zc @ gam)[None, :]
        r2 = factor * np.linalg.norm(resid) ** 2
        if np.linalg.norm(L @ (anchor - center)) ** 2 <= r2 * (1 + 1e-10):
            regs.append(region(name, center, L / np.sqrt(r2), anchor, TOTAL))
        zyr = zy + eps * zmean * ymean.sum()
        rhs_r = solve_triangular(Lr.T, gridge - cross.T @ invr @ zyr, lower=True); beta = solve_triangular(Lr, rhs_r)
        if beta.min() < 0: beta = nnls(Lr, rhs_r, maxiter=1000)[0]
        gamma = invr @ (zyr - cross @ beta)
        intercepts = (TRAIN / (TRAIN + rho)) * (ymean - xmean @ beta - zmean @ gamma)
        pred = intercepts[:, None] + (z[TRAIN:] @ gamma)[None, :] + x[:, TRAIN:] @ beta
        losses.append(float(np.mean((y[:, TRAIN:] - pred) ** 2))); fits.append(beta)
    best = int(np.argmin(losses))
    return regs, fits[best], SPECS[best]


def review(seed, locations=500, baseline='proxy'):
    """The two paired portfolios of one seed: productivity unrelated to the inherited shares, and justified by them."""
    legacy, full, other, base, noise, tail, unrelated, justified = data_for(seed)
    x = full[:locations]; geo = geometry(x)
    old = tail[:, :locations].sum(axis=1); old *= TOTAL / old.sum()
    adj = {'hidden': 0, 'oracle': base[:locations], 'proxy': base[:locations] + noise[:locations]}[baseline]
    out = {}
    for structure, beta in (('unrelated', unrelated), ('justified', justified)):
        y = x @ beta + other[:locations]
        regs, selected, name = compact_fit(x, y - adj, geo)
        nominal = capped_best(selected, old)
        proposed, res = audit(regs, old, selected, nominal)
        truth = beta @ np.log1p(waterfill(beta, TOTAL)[0])
        out[structure] = dict(lb=res['lb'], ub=res['ub'], state5=state(res, 0.05), selected_specification=name,
                              true_gain_of_proposal=float(beta @ (np.log1p(proposed) - np.log1p(old)) / truth),
                              legacy_share_before=float(old[legacy].sum() / TOTAL), legacy_share_proposed=float(proposed[legacy].sum() / TOTAL),
                              starting_budget=old.tolist(), proposed_budget=proposed.tolist(), legacy=legacy.tolist())
    return out

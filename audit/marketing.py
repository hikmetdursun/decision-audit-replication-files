"""Three-channel marketing simulation: data generation, the six baseline specifications, the declared class and one audit.

Media response: each geographic unit's weekly outcome is baseline demand plus sum_j beta_j log(1 + adstock_j / s). A budget
x on the simplex {x >= 0, sum x = C} has value V_beta(x) = sum_j beta_j log(1 + x_j / s), and its relative regret under beta
is 1 - V_beta(x) / max_z V_beta(z).

Six baseline specifications (unit effects plus 0 to 5 time terms) are fitted on the first 80% of weeks with nonnegative media
coefficients. The recommendation is the optimal budget of the specification with the smallest validation error. For each
specification the declared class keeps the nonnegative coefficient vectors inside the joint 95% F region of the profiled
media coefficients. The class is the union of the six regions.
"""
import itertools
from functools import lru_cache
import numpy as np
from scipy.stats import f as fdist
from .regret import certified_relative_regret

C, S, RIDGE = 500.0, 100.0, 1e-3
SPECS = ['FE', 'trend', 'harm1', 'harm2', 'harm3', 'quadratic']
SETTINGS = dict(U=20, T=156, J=3, d=.6, P=52, phi=.3, delta=1., gamma_season=.3, sigma_eps=.06, sigma_eta=.05, nu=(5., 4.8, 4.6), lam=.9)
PRODUCTIVITY = {'A': (.30, .35, .40), 'B': (.15, .35, .55)}
CELLS = {f'xi{xi}_prod{p}_{b}': dict(sigma_xi=xi, prod=p, baseline=b) for xi in (.2, .8) for p in ('A', 'B') for b in ('hidden', 'oracle')}


def generate_data(U=20, T=156, J=3, d=0.60, P=52, alpha_true=None, lam=0.9, phi=0.3, delta=1.0, gamma_season=0.3,
                  sigma_eps=0.10, sigma_eta=0.05, sigma_xi=0.20, nu=None, s=100.0, rng=None):
    """One panel: AR(1) common factor, unit baselines with trend and season, log-normal spend driven by the common factor
    (the source of confounding), geometric adstock, logarithmic saturation and noise."""
    if rng is None:
        rng = np.random.default_rng()
    alpha_true = np.asarray([0.30, 0.35, 0.40] if alpha_true is None else alpha_true)[:J]
    nu = np.asarray([5.0, 4.8, 4.6] if nu is None else nu)[:J]
    c = np.zeros(T)
    for t in range(1, T):
        c[t] = phi * c[t - 1] + rng.normal(0, 1)
    c = (c - c.mean()) / (c.std() + 1e-9)
    a_u = rng.normal(5.0, 0.5, size=U)
    b_u = rng.normal(0.01, 0.005, size=U)
    t_idx = np.arange(T)
    season = gamma_season * np.sin(2 * np.pi * t_idx / P)
    Baseline = np.zeros((U, T))
    for u in range(U):
        mu = np.zeros(T); mu[0] = a_u[u]
        for t in range(1, T):
            innov = rng.normal(0, sigma_eta)
            mu[t] = a_u[u] + b_u[u] * t + season[t] + phi * mu[t - 1] + delta * c[t] + innov
        Baseline[u] = mu
    X_spend = np.zeros((J, U, T))
    for j in range(J):
        for u in range(U):
            xi = rng.normal(0, sigma_xi, size=T)
            X_spend[j, u, :] = np.exp(nu[j] + lam * c + xi)
    Adstock = np.zeros((J, U, T))
    for j in range(J):
        for u in range(U):
            ads = 0.0
            for t in range(T):
                ads = X_spend[j, u, t] + d * ads
                Adstock[j, u, t] = ads
    Marketing = np.zeros((U, T))
    for j in range(J):
        Marketing += alpha_true[j] * np.log1p(Adstock[j] / s)
    eps = rng.normal(0, sigma_eps, size=(U, T))
    return dict(Y=Baseline + Marketing + eps, X_spend=X_spend, Adstock=Adstock, Baseline=Baseline, common_factor=c, alpha_true=alpha_true)


def make_data(seed, cell):
    """The simulated panel of one cell and seed. With a measured ('oracle') baseline the outcome is net of baseline demand."""
    k = CELLS[cell]; alpha = np.array(PRODUCTIVITY[k['prod']])
    st = SETTINGS
    d = generate_data(U=st['U'], T=st['T'], J=st['J'], d=st['d'], P=st['P'], alpha_true=alpha, lam=st['lam'], phi=st['phi'],
                      delta=st['delta'], gamma_season=st['gamma_season'], sigma_eps=st['sigma_eps'], sigma_eta=st['sigma_eta'],
                      sigma_xi=k['sigma_xi'], nu=np.array(st['nu']), s=S, rng=np.random.default_rng(int(seed)))
    if k['baseline'] == 'oracle':
        d = dict(d); d['Y'] = d['Y'] - d['Baseline']
    d['alpha'] = alpha
    return d


@lru_cache(maxsize=128)
def design(U, T, spec):
    """Unit effects and the time terms of one specification; the mask marks the fitting weeks (first 80%)."""
    t = np.tile(np.arange(T), U)
    base = [np.repeat(np.eye(U), T, axis=0)]
    k = SPECS.index(spec)
    if k >= 1: base.append((t / T)[:, None])
    if k == 5: base.append(((t / T) ** 2)[:, None])
    for h in range(1, min(3, max(0, k - 1)) + 1):
        base.extend([np.sin(2 * np.pi * h * t / 52)[:, None], np.cos(2 * np.pi * h * t / 52)[:, None]])
    Z = np.hstack(base)
    mask = t < T - max(1, int(T * .2))
    Zt = Z[mask]
    return Z, mask, np.linalg.inv(Zt.T @ Zt + RIDGE * np.eye(Zt.shape[1]))


def fit(data, spec):
    """Nonnegative media coefficients of one specification (exact active-set search) and its validation error."""
    U, T = data['Y'].shape
    Z, mask, Hinv = design(U, T, spec)
    M = np.log1p(data['Adstock'] / S).reshape(3, -1).T
    y = data['Y'].reshape(-1)
    Zt, Mt, yt = Z[mask], M[mask], y[mask]
    cross = Zt.T @ Mt; zy = Zt.T @ yt
    H = Mt.T @ Mt + RIDGE * np.eye(3) - cross.T @ Hinv @ cross; H = (H + H.T) / 2
    g = Mt.T @ yt - cross.T @ Hinv @ zy
    best, val = None, np.inf
    for bits in itertools.product([False, True], repeat=3):
        free = np.array(bits); b = np.zeros(3)
        if free.any(): b[free] = np.linalg.solve(H[np.ix_(free, free)], g[free])
        if np.any(b < -1e-9): continue
        b = np.maximum(b, 0); obj = .5 * b @ H @ b - g @ b
        if obj < val: best, val = b, obj
    a = Hinv @ (zy - cross @ best)
    err = y[~mask] - (Z[~mask] @ a + M[~mask] @ best)
    return dict(beta=best, mse=float(np.mean(err ** 2)))


def value(x, beta):
    return np.log1p(np.asarray(x) / S) @ np.asarray(beta).T


def allocate(beta):
    """Optimal budget under beta: water filling on the simplex (exact KKT solution)."""
    beta = np.asarray(beta)
    if not np.any(beta > 0): return np.full(len(beta), C / len(beta))
    order = np.argsort(beta)[::-1]
    for k in range(1, len(beta) + 1):
        nu = beta[order[:k]].sum() / (C + k * S)
        if k == len(beta) or beta[order[k]] <= nu * S:
            return np.maximum(beta / nu - S, 0)
    raise RuntimeError('allocation active set not found')


def relative_regret(beta, x):
    opt = value(allocate(beta), beta)
    return float((opt - value(x, beta)) / opt)


def region(data, spec):
    """Joint 95% F region of the profiled media coefficients: {beta : ||L (beta - center)|| <= 1}. Returns (center, L) or None
    when the region holds no nonnegative point."""
    Z, mask, _ = design(*data['Y'].shape, spec)
    M = np.log1p(data['Adstock'] / S).reshape(3, -1).T[mask]
    y = data['Y'].reshape(-1)[mask]; Z = Z[mask]
    P = np.linalg.inv(Z.T @ Z); cross = Z.T @ M; zy = Z.T @ y
    H = M.T @ M - cross.T @ P @ cross; H = (H + H.T) / 2
    g = M.T @ y - cross.T @ P @ zy
    center = np.linalg.solve(H, g); c0 = y @ y - zy @ P @ zy
    unrestricted = float(c0 - g @ center); best = None
    for bits in itertools.product([False, True], repeat=3):
        a = np.array(bits); b = np.zeros(3)
        if a.any(): b[a] = np.linalg.solve(H[np.ix_(a, a)], g[a])
        if b.min() >= -1e-9:
            b = np.maximum(b, 0); loss = float(c0 + b @ H @ b - 2 * g @ b)
            if best is None or loss < best: best = loss
    df = len(y) - np.linalg.matrix_rank(np.column_stack([Z, M]))
    r2 = 3 * fdist.ppf(.95, 3, df) * unrestricted / df
    if r2 <= 0 or best - unrestricted > r2 * (1 + 1e-12) + 1e-12 or r2 < 1e-12 * max(unrestricted, 1.):
        return None
    return center, np.linalg.cholesky(H).T / np.sqrt(r2)


def audit_block(cell, data_seed, bootstrap_seed, refits=100, tolerance=0.05):
    """Regenerate one simulated block and audit its recommendation.

    Returns the selected specification and budget, the class bracket for the worst relative regret (lower bound attained by
    an explicit admitted model, upper bound from a Lipschitz cover), and the largest relative regret among the bootstrap
    refits that lie in the class. The state at the tolerance is 'challenger' when the class lower bound exceeds it,
    'completed' when the class upper bound is below it, and 'unresolved' otherwise. The block is flagged when it has a
    challenger, and the refits miss it when none of the admitted refits exceeds the tolerance."""
    data = make_data(data_seed, cell)
    fits = [fit(data, s) for s in SPECS]
    k = int(np.argmin([f['mse'] for f in fits])); chosen = allocate(fits[k]['beta'])
    regions = {s: region(data, s) for s in SPECS}
    per_spec = {}
    for s, reg in regions.items():
        if reg is None:
            per_spec[s] = None; continue
        cen, L = reg
        rr = certified_relative_regret(L, cen, chosen, C, S, value, allocate)
        per_spec[s] = dict(lower=rr['relative_regret_LB'], upper=rr['relative_regret_UB'])
    nonempty = [v for v in per_spec.values() if v is not None]
    lower = max(v['lower'] for v in nonempty); upper = max(v['upper'] for v in nonempty)
    # bootstrap refits: resample whole units with replacement, refit every specification, keep the refits inside the class
    rng = np.random.default_rng(int(bootstrap_seed)); U = data['Y'].shape[0]
    Ad = data['Adstock'].reshape(3, U, -1); admitted = []; n_refits = 0
    for _ in range(refits):
        idx = rng.integers(0, U, size=U)
        d2 = dict(data); d2['Y'] = data['Y'][idx]; d2['Adstock'] = Ad[:, idx, :].reshape(3, -1)
        for s in SPECS:
            b = fit(d2, s)['beta']; n_refits += 1
            if any(reg is not None and np.linalg.norm(reg[1] @ (b - reg[0])) <= 1 + 1e-8 for reg in regions.values()):
                admitted.append(b)
    boot = max(relative_regret(b, chosen) for b in admitted) if admitted else float('nan')
    return dict(cell=cell, data_seed=int(data_seed), bootstrap_seed=int(bootstrap_seed), selected_specification=SPECS[k],
                recommended_budget=[float(v) for v in chosen], per_specification=per_spec,
                class_lower=float(lower), class_upper=float(upper), flagged=bool(lower > tolerance),
                state='challenger' if lower > tolerance else 'completed' if upper < tolerance else 'unresolved',
                refits=n_refits, admitted_refits=len(admitted), admitted_refit_max_regret=float(boot),
                missed_by_admitted_refits=bool(lower > tolerance and not boot > tolerance))

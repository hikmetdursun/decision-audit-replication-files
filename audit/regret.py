"""Worst relative regret of a fixed three-channel budget over one ellipsoidal class of nonnegative media coefficients.

Class: Theta = {beta >= 0 : ||L (beta - c)||_2 <= 1} with L invertible. Let g(z) = log(1 + z/s) and
h(d) = max_{beta in Theta} beta'd. Suppose every admitted model has a positive optimum. For budget x and 0 <= t <= 1, some
beta in Theta has relative regret at least 1 - t exactly when Phi(t) = max_z h(t g(z) - g(x)) >= 0. Phi is nondecreasing
in t, so bisection on t brackets the worst relative regret. The maximization over z is a branch and bound on the
two-dimensional budget simplex with a Lipschitz cover. The cover's anchors and cell widths are exact dyadic numbers on the
unit simplex u = z / C, and a cell is kept when u1 + u2 < 1, so the cells do not depend on the units of the budget.

Relative regret does not change when every coefficient is multiplied by the same positive number. The routine therefore
divides the coefficients by a power of two that brings the class to unit size, and it checks every model it returns in
the caller's units. Two estimates of h keep the two kinds of decision apart.

Lower side (positive tests). On each face, the set of coefficients allowed to be positive, the maximizer of beta'd over the
slice of the ellipsoid is explicit. It is computed from an orthogonal factorization, and the full face keeps the exact
center c and radius 1. A candidate is moved toward its face center by the fraction 2^-30 of the face radius and counts only
when it is nonnegative and inside the region. A positive test returns such a model. The routine accepts it only when the
caller's value and allocation functions give it a relative regret of at least 1 - t (up to 1e-12) and it lies in the
original region: every coefficient is nonnegative, and its squared region norm, evaluated exactly in rational arithmetic
on the caller's binary64 values of L, c and the model, is at most 1. When the center c is nonnegative and a candidate fails
this check, the points 2^-28, 2^-20 and 2^-12 of the way from it toward c are checked in the same way, and the first that
passes replaces it. The lower end of the bracket is the relative regret of the model of the last accepted test, or zero.

Upper side (negative tests). Every lambda >= 0 gives h(d) <= c'(d + lambda) + ||L^{-T} (d + lambda)||_2, because
beta'd <= beta'(d + lambda) for beta >= 0 and the right side is the support of the whole ellipsoid. The routine uses the
smaller of this bound at lambda = 0 and at the multiplier of the best face, so the bound does not depend on the faces being
computed accurately. The coordinate maxima in the cell bounds are bounded the same way. A negative test needs every cell
bound to fall below zero by more than max(1e-9, 64 eps cond(L)) times the size of the terms of its support bound.

A test that neither side decides moves neither end of the bracket, so the comparison stays open.
"""
import itertools
from fractions import Fraction
import numpy as np
from scipy.linalg import solve_triangular

SHRINK = 1. - 2. ** -30      # candidates on a face boundary move this far toward the face center
FACES = [F for k in (1, 2, 3) for F in itertools.combinations(range(3), k)]


def slices(L, c):
    """Geometry of Theta in normalized units: the unit (a power of two), the factor of L, each face's slice and the margin
    of the negative tests."""
    L = np.asarray(L, float); c = np.asarray(c, float)
    if L.shape != (3, 3) or c.shape != (3,) or not (np.isfinite(L).all() and np.isfinite(c).all()):
        raise ValueError('L must be a finite 3 x 3 matrix and c a finite 3-vector')
    Q, R = np.linalg.qr(L)
    if not np.all(np.abs(np.diag(R)) > 0):
        raise ValueError('L must be invertible')
    # largest coordinate of the enclosing ellipsoid, |c_j| + ||L^{-T} e_j||, rounded to a power of two
    extent = np.max(np.abs(c) + np.hypot.reduce(solve_triangular(R, np.eye(3), trans='T'), axis=0))   # no overflow in extreme units
    unit = float(np.ldexp(1., int(np.round(np.log2(extent)))))
    Ls, Rs, cs = L * unit, R * unit, c / unit          # exact: the unit is a power of two
    b = L @ c                                          # equals Ls @ cs
    geo = dict(unit=unit, L=Ls, Rinv=solve_triangular(Rs, np.eye(3)), c=cs, b=b, zero=bool(np.linalg.norm(b) <= 1 + 1e-12),
               margin=max(1e-9, 64 * np.finfo(float).eps * np.linalg.cond(Rs)), faces=[])
    for F in FACES:
        k = len(F); F = list(F)
        if k == 3:                                     # the full face keeps the exact center and radius 1
            geo['faces'].append(dict(F=F, Q1=Q, Rinv=geo['Rinv'], cF=cs, r=np.zeros(3), rho=1.)); continue
        Qf, Rf = np.linalg.qr(Ls[:, F], mode='complete')
        R1 = Rf[:k, :k]
        if not np.all(np.abs(np.diag(R1)) > 0): continue
        y = Qf.T @ b; rho2 = 1. - float(y[k:] @ y[k:])
        if not rho2 > 0: continue                      # the slice is empty or a single point
        geo['faces'].append(dict(F=F, Q1=Qf[:, :k], Rinv=solve_triangular(R1, np.eye(k)), cF=solve_triangular(R1, y[:k]),
                                 r=Qf[:, k:] @ y[k:], rho=float(np.sqrt(rho2))))
    return geo


def support(geo, D):
    """Bounds on h(d) for every row d of D (n x 3), in normalized coefficient units.

    Returns (upper, size, lower, models): an upper bound on h(d), the size of the terms of that bound (for the margin), the
    largest nonnegative value beta'd of a checked candidate (-inf when there is none), and that candidate. Only a
    nonnegative value can make a sign test positive, so candidates with negative values are not checked."""
    D = np.asarray(D, float); n = D.shape[0]
    Ls, cs = geo['L'], geo['c']
    lower = np.full(n, -np.inf); models = np.zeros((n, 3))
    best = np.full(n, -np.inf); mult = np.zeros((n, 3))  # value and multiplier vector of the best proper face
    for s in geo['faces']:
        F, k = s['F'], len(s['F'])
        dF = D[:, F]
        w = dF @ s['Rinv']                                                       # rows R1^{-T} d_F
        nw = np.sqrt(np.einsum('ij,ij->i', w, w))
        val = dF @ s['cF'] + s['rho'] * nw                                       # maximum over the slice
        rows = np.arange(n) if k < 3 else np.flatnonzero(val >= 0)              # the full face needs candidates only here
        with np.errstate(invalid='ignore', divide='ignore'):
            unitw = np.where(nw[rows, None] > 0, w[rows] / nw[rows, None], 0.)
        bF = s['cF'][None, :] + (SHRINK * s['rho']) * (unitw @ s['Rinv'].T)     # candidate, moved toward the face center
        cval = np.einsum('ij,ij->i', bF, dF[rows]); low = bF.min(1) if len(rows) else np.zeros(0)
        sel = np.flatnonzero((low >= 0) & (cval >= 0) & (cval > lower[rows]))
        if len(sel):
            beta = np.zeros((len(sel), 3)); beta[:, F] = bF[sel]
            ok = np.linalg.norm((beta - cs) @ Ls.T, axis=1) <= 1.
            idx = rows[sel[ok]]; lower[idx] = cval[sel[ok]]; models[idx] = beta[ok]
        if k == 3:
            up = val; size = np.abs(D) @ np.abs(cs) + nw                         # the support of the whole ellipsoid
            continue
        cand = np.flatnonzero((low >= -1e-9) & (val > best))                     # the proper face that can attain h
        if len(cand):                                                            # v = mu u, mu = ||w|| / rho
            best[cand] = val[cand]
            mult[cand] = -(nw[cand] / s['rho'])[:, None] * s['r'][None, :] + w[cand] @ s['Q1'].T
    use = np.flatnonzero(np.isfinite(best))
    if len(use):
        y = D[use] + np.maximum(mult[use] @ Ls - D[use], 0.)                    # d + lambda, any lambda >= 0
        nrm = np.sqrt(np.einsum('ij,ij->i', y @ geo['Rinv'], y @ geo['Rinv']))  # ||L^{-T} y||, normalized units
        q = y @ cs + nrm
        smaller = q < up[use]
        idx = use[smaller]
        up = up.copy(); up[idx] = q[smaller]; size[idx] = np.abs(y[smaller]) @ np.abs(cs) + nrm[smaller]
    return up, size, lower, models


def _sign_test(geo, B, gx, C, S, t, max_rounds=30, max_cells=600000):
    """Is Phi(t) >= 0? Returns (True, beta, z) with a checked model in the caller's units, (False, None, None) when the cover
    proves Phi(t) < 0, or (None, None, None) when the test is undecided within its budget."""
    # Unit-simplex coordinates: anchors u and widths uw are exact dyadic numbers, the strict test u1 + u2 < 1 needs no
    # tolerance, and budget units enter only through z = C u.
    B = np.maximum(np.where(np.isnan(B), np.inf, np.asarray(B, float)), 0.)
    u = np.array([(i / 8., j / 8.) for i in range(8) for j in range(8) if i + j < 8]); uw = np.full(len(u), 1 / 8.)
    for _ in range(max_rounds):
        a = C * u; widths = C * uw
        z1 = a[:, 0]; z2 = a[:, 1]; z3 = C * (1. - u[:, 0] - u[:, 1]); Z = np.column_stack([z1, z2, z3])
        up, size, low, models = support(geo, t * np.log1p(Z / S) - gx)
        k = int(np.argmax(low))
        if low[k] >= 0: return True, geo['unit'] * models[k], Z[k]
        zmin = np.column_stack([z1, z2, np.maximum(z3 - 2 * widths, 0.)])
        with np.errstate(invalid='ignore'):
            K = t * B[None, :] / (S + zmin)
            ub = up + K[:, 0] * widths + K[:, 1] * widths + K[:, 2] * 2 * widths
            proved = ub + geo['margin'] * size < 0                               # nan never counts as proved
        if proved.all(): return False, None, None
        keep = ~proved; u = u[keep]; uw = uw[keep]; half = uw / 2
        new_u = np.concatenate([u, u + np.column_stack([half, np.zeros_like(half)]), u + np.column_stack([np.zeros_like(half), half]), u + np.column_stack([half, half])])
        new_w = np.concatenate([half] * 4); feas = new_u[:, 0] + new_u[:, 1] < 1.; u, uw = new_u[feas], new_w[feas]
        if len(u) > max_cells: break
    return None, None, None


def check_model(L, c, x, beta, value, allocate):
    """Membership and relative regret of a model, in the caller's units. Returns (inside, regret, norm).

    inside requires finite, nonnegative coefficients and a squared region norm ||L (beta - c)||^2 of at most 1, evaluated
    exactly in rational arithmetic on the binary64 values given. norm is the floating-point region norm, for reporting.
    """
    beta = np.asarray(beta, float)
    norm = float(np.linalg.norm(np.asarray(L, float) @ (beta - np.asarray(c, float))))
    if not (np.isfinite(beta).all() and beta.min() >= 0 and beta.max() > 0 and norm <= 1.):
        return False, float('nan'), norm
    # Cancellation can hide an exterior point from the floating-point norm when L is nearly singular, so the squared
    # norm of the candidates that pass the inexpensive checks above is evaluated exactly.
    delta = [Fraction(float(b)) - Fraction(float(a)) for b, a in zip(beta, c)]
    squared_norm = sum(
        sum(Fraction(float(v)) * d for v, d in zip(row, delta)) ** 2
        for row in L
    )
    if squared_norm > 1:
        return False, float('nan'), norm
    own = float(value(allocate(beta), beta))
    if not (np.isfinite(own) and own > 0):
        return False, float('nan'), norm
    return True, float(1 - value(x, beta) / own), norm


def certified_relative_regret(L, c, x, C, S, value, allocate, tol_t=1e-5, max_probes=24):
    """Bracket [lower, upper] for max over Theta of the relative regret 1 - V_beta(x) / max_z V_beta(z).

    Bisection on t. After the first undecided test the routine probes the two gaps between the proved bracket and the
    undecided points, because every decided test is a proof wherever it is taken. A bracket of width about 1e-4 that stays
    open near the worst case is the normal outcome. The lower end is the relative regret of the model of the last accepted
    positive test, evaluated with the caller's value and allocation functions, or zero when no test was accepted. The upper
    end is 1 - t at the largest t that a negative test proved, or one. Requires that the zero vector is not in Theta."""
    geo = slices(L, c)
    if geo['zero']:
        return dict(zero_tie=True, relative_regret_LB=0., relative_regret_UB=1.)
    B = support(geo, np.eye(3))[0]                    # upper bounds on the largest coordinates, normalized units
    gx = np.log1p(np.asarray(x, float) / S)
    lo, hi = 0., 1.; best, wit, wnorm = 0., None, None; probes = 0
    u_lo = u_hi = None
    while hi - lo > tol_t:
        if u_lo is None:
            t = (lo + hi) / 2
        else:
            gap_lo, gap_hi = u_lo - lo, hi - u_hi
            if (gap_lo <= tol_t and gap_hi <= tol_t) or probes >= max_probes: break
            t = (lo + u_lo) / 2 if gap_lo >= gap_hi else (u_hi + hi) / 2
            probes += 1
        res, b, z = _sign_test(geo, B, gx, C, S, t)
        if res is True:                               # accepted only after the check in the caller's units
            inside, r, norm = check_model(L, c, x, b, value, allocate)
            if not inside and np.all(np.asarray(c) >= 0):
                # The center is feasible: retry points on the segment toward it and check each rounded vector exactly.
                for fraction in (2. ** -28, 2. ** -20, 2. ** -12):
                    trial = b + fraction * (np.asarray(c) - b)
                    inside, r, norm = check_model(L, c, x, trial, value, allocate)
                    if inside:
                        b = trial
                        break
            if inside and r >= 1 - t - 1e-12:
                best, wit, wnorm = r, b, norm         # the model of the last accepted positive test
            else:
                res = None
        if res is True:
            hi = t
            if u_lo is not None: u_lo, u_hi = (None, None) if t <= u_lo else (u_lo, min(u_hi, t))
        elif res is False:
            lo = t
            if u_lo is not None: u_lo, u_hi = (None, None) if t >= u_hi else (max(u_lo, t), u_hi)
        else:
            if u_lo is None: u_lo = u_hi = t
            elif t < u_lo: u_lo = t
            else: u_hi = t
    out = dict(zero_tie=False, relative_regret_LB=float(best), relative_regret_UB=float(1 - lo))
    if wit is not None:
        out['witness_beta'] = [float(v) for v in wit]; out['witness_region_norm'] = wnorm
    return out

"""Changing the budget units must not change the audit.

Multiplying the budget C and the saturation scale s by the same factor, with the plan's shares fixed, leaves the decision
problem unchanged. This test runs the relative-regret routine of audit/regret.py at eight budget scales and requires:

1. Known model. For the class with L = 1e6 I and center (1, 0.001, 0.001), the center is an admitted model whose own
   test value is positive at t = 0.55 (plan shares 0.3, 0.7, 0; C/s = 5). The sign test must answer "positive" at every
   scale.
2. Full routine on that class. At every scale the bracket must be finite, ordered and inside [0, 1]; its upper end must be
   at least the center's relative regret; its lower end must be supported by the returned model, which must be
   nonnegative and inside the class up to region norm 1 + 1e-7; and the bracket must equal the one at C = 500 to 1e-9.
3. Seeded random classes. For 20 random classes, plans and ratios C/s, the sign tests at four levels and the full
   bracket must agree with those at C = 500 (decisions exactly, bracket ends to 1e-9).

Usage, from the repository folder:  python tests/test_scale_invariance.py [path to another regret.py, for comparison]
Exit status 0 when every requirement holds. Runs in a few minutes.
"""
import importlib.util, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'audit', 'regret.py')
spec = importlib.util.spec_from_file_location('regret_under_test', path); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
SCALES = [5e-13, 1e-12, 2e-12, 1e-11, 1e-6, 1., 500., 1e9]
TOL_BRACKET, TOL_SUPPORT, TOL_NORM = 1e-9, 1e-12, 1e-7
fail = []; report = dict(module=os.path.relpath(path, os.path.join(HERE, '..')), scales=SCALES, part1=[], part2=[], part3={})


def tools(C, S):
    def value(z, b): return float(np.log1p(np.asarray(z) / S) @ np.asarray(b))
    def allocate(b):
        b = np.asarray(b, float); order = np.argsort(b)[::-1]
        for k in range(1, len(b) + 1):
            nu = b[order[:k]].sum() / (C + k * S)
            if k == len(b) or b[order[k]] <= nu * S: return np.maximum(b / nu - S, 0)
    return value, allocate


def rel(beta, x, C, S):
    value, allocate = tools(C, S); return 1 - value(x, beta) / value(allocate(beta), beta)


def run(C, S, L, c, x):
    value, allocate = tools(C, S)
    try:
        return R.certified_relative_regret(L, c, x, C, S, value, allocate)
    except Exception as e:
        return dict(error=type(e).__name__ + ': ' + str(e))


# ---- Parts 1 and 2: the known model
L = 1e6 * np.eye(3); c = np.array([1., .001, .001]); t = .55; ref = None
for C in SCALES:
    S = C / 5.; x = C * np.array([.3, .7, 0.]); gx = np.log1p(x / S)
    phi = float(c @ (t * np.log1p(np.array([C, 0., 0.]) / S) - gx)); assert phi > 0
    sl = R.slices(L, c); B = R.support(sl, np.eye(3))[0]
    try:
        res = {True: 'positive', False: 'negative', None: 'undecided'}[R._sign_test(sl, B, gx, C, S, t, max_rounds=5, max_cells=20000)[0]]
    except Exception as e:
        res = 'exception: ' + type(e).__name__
    report['part1'].append(dict(C=C, known_model_value=phi, sign_test=res))
    if res != 'positive': fail.append(f'part 1, C={C}: sign test {res}')
    out = run(C, S, L, c, x); row = dict(C=C)
    if 'error' in out:
        fail.append(f'part 2, C={C}: {out["error"]}'); row['error'] = out['error']; report['part2'].append(row); continue
    lo, hi = out['relative_regret_LB'], out['relative_regret_UB']; known = rel(c, x, C, S)
    row.update(lower=lo, upper=hi, known_model_regret=known)
    if not (np.isfinite(lo) and np.isfinite(hi) and 0 <= lo <= hi <= 1): fail.append(f'part 2, C={C}: bracket [{lo}, {hi}] not finite, ordered and inside [0, 1]')
    if hi < known - TOL_SUPPORT: fail.append(f'part 2, C={C}: upper end {hi} below the known model regret {known}')
    w = np.asarray(out.get('witness_beta', [np.nan] * 3))
    if np.isfinite(w).all():
        norm = float(np.linalg.norm(L @ (w - c))); wr = rel(w, x, C, S)
        row.update(witness_region_norm=norm, witness_regret=wr)
        if w.min() < 0 or norm > 1 + TOL_NORM: fail.append(f'part 2, C={C}: returned model outside the class (norm {norm})')
        if lo > wr + TOL_SUPPORT: fail.append(f'part 2, C={C}: lower end {lo} not supported by the returned model ({wr})')
    elif lo > 0: fail.append(f'part 2, C={C}: positive lower end without a returned model')
    if C == 500.: ref = (lo, hi)
    report['part2'].append(row)
if ref is not None:
    for row in report['part2']:
        if 'lower' in row and max(abs(row['lower'] - ref[0]), abs(row['upper'] - ref[1])) > TOL_BRACKET:
            fail.append(f"part 2, C={row['C']}: bracket differs from C=500 by more than {TOL_BRACKET}")

# ---- Part 3: seeded random classes
rng = np.random.default_rng(20261121); n = 0; worst = 0.
for trial in range(20):
    A = rng.normal(size=(3, 3)); Lr = np.linalg.cholesky(A @ A.T + 3 * np.eye(3)).T * rng.uniform(2, 30)
    cr = rng.uniform(.3, 2., size=3); sh = rng.dirichlet(np.ones(3)); ratio = rng.uniform(1., 10.)
    if np.linalg.norm(Lr @ cr) <= 1.05: continue          # the class must exclude the zero model
    cur = {}
    for C in [500.] + [s for s in SCALES if s != 500.]:
        S = C / ratio; x = C * sh; gx = np.log1p(x / S)
        sl = R.slices(Lr, cr); B = R.support(sl, np.eye(3))[0]; B = np.where(np.isfinite(B), B, 0.)
        try:
            signs = tuple(R._sign_test(sl, B, gx, C, S, tt, max_rounds=12, max_cells=60000)[0] for tt in (.5, .8, .95, .99))
        except Exception as e:
            fail.append(f'part 3, trial {trial}, C={C}: {type(e).__name__}'); continue
        out = run(C, S, Lr, cr, x)
        if 'error' in out: fail.append(f'part 3, trial {trial}, C={C}: {out["error"]}'); continue
        cur[C] = (signs, out['relative_regret_LB'], out['relative_regret_UB'])
        if C != 500. and 500. in cur:
            n += 1; r0 = cur[500.]
            if cur[C][0] != r0[0]: fail.append(f'part 3, trial {trial}, C={C}: decisions {cur[C][0]} differ from {r0[0]}')
            d = max(abs(cur[C][1] - r0[1]), abs(cur[C][2] - r0[2])); worst = max(worst, d)
            if d > TOL_BRACKET: fail.append(f'part 3, trial {trial}, C={C}: bracket differs by {d}')
report['part3'] = dict(comparisons=n, largest_bracket_difference=worst)
report['failures'] = fail; report['pass'] = not fail
print(json.dumps(report, indent=1, default=float))
sys.exit(0 if not fail else 1)

"""Numerical controls for the relative-regret routine: coefficient units and thin ellipsoids.

The routine must never support a lower end with a model outside the class, and never return an upper end below the regret
of a model that the class contains. This test runs audit/regret.py with the value and allocation functions of
audit/marketing.py (budget 500, saturation scale 100) on three problems:

1. Coefficient units. The class with center k (0.5, -0.998, 0) and L = I / k, for the plan that puts the whole budget on
   channel 1. Every model in this class makes that plan optimal, so the worst relative regret is zero. At every unit k
   the bracket must contain zero and lie below 5%, and the bracket must equal the one at k = 1 within 1e-9.
2. Thin ellipsoids. The class with center (1, 1, 1) and L with rows (h, h, 0), (0, 2, 0), (0, 0, 2), for h = 252,000 and
   10^6, which is long in two directions and thin in the third. The center is in the class, and the plan with the whole
   budget on channel 1 has relative regret 39.1% under it. The model (1.45, 0.55, 1) is in the class, and the plan that is
   optimal under the center has relative regret 6.7% under it. For h = 252,000 the model (0.51, 1.49, 1) is strictly inside
   the class and gives the first plan a relative regret of 71.4%. Each upper end must be at least the regret of every
   known model.
3. A nearly singular factor. The class with center (1, 1, 1) and the upper-triangular L with rows (h, h + 1, h),
   (0, 2, 0.5), (0, 0, 2), for h = 10^13, and the plan with the whole budget on channel 1. Cancellation in the
   floating-point region norm can make a point just outside this class look inside it.
4. Every returned model must be nonnegative and belong to the class. Membership is decided by this test's own exact
   calculation: the squared region norm in rational arithmetic on the binary64 values of L, c and the model. The lower end
   must equal the returned model's relative regret. The membership check of audit/regret.py, check_model, must also reject
   a point that is just outside the class in exact arithmetic but inside it in floating point.

Usage, from the repository folder:  python tests/test_numerical_controls.py [path to another regret.py, for comparison]
Exit status 0 when every requirement holds. Runs in under a minute.
"""
import importlib.util, json, os, sys
from fractions import Fraction
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from audit import marketing as M

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'audit', 'regret.py')
spec = importlib.util.spec_from_file_location('regret_under_test', path); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
fail = []; report = dict(module=os.path.relpath(path, os.path.join(HERE, '..')), cases=[])


def exact_excess(L, c, beta):
    """||L (beta - c)||^2 - 1 in exact rational arithmetic on the binary64 values given."""
    d = [Fraction(float(b)) - Fraction(float(a)) for b, a in zip(beta, c)]
    return sum(sum(Fraction(float(v)) * e for v, e in zip(row, d)) ** 2 for row in np.asarray(L, float)) - 1


def run(name, L, c, x, known=()):
    try:
        out = R.certified_relative_regret(L, c, x, M.C, M.S, M.value, M.allocate)
    except Exception as e:
        fail.append(f'{name}: {type(e).__name__}: {e}'); report['cases'].append(dict(case=name, error=str(e))); return None
    lo, hi = out['relative_regret_LB'], out['relative_regret_UB']; row = dict(case=name, lower=lo, upper=hi)
    if not (np.isfinite(lo) and np.isfinite(hi) and 0 <= lo <= hi <= 1):
        fail.append(f'{name}: bracket [{lo}, {hi}] not finite, ordered and inside [0, 1]')
    w = out.get('witness_beta')
    if w is not None:
        w = np.asarray(w, float); norm = float(np.linalg.norm(L @ (w - c))); row.update(model=w.tolist(), model_region_norm=norm)
        ex = exact_excess(L, c, w) if np.isfinite(w).all() else None
        row['model_exact_squared_norm_minus_1'] = None if ex is None else float(ex)
        if not (np.isfinite(w).all() and w.min() >= 0 and ex <= 0):
            fail.append(f'{name}: returned model outside the class (smallest coefficient {w.min()}, region norm {norm}, '
                        f'exact squared norm minus 1 {row["model_exact_squared_norm_minus_1"]})')
        else:
            r = M.relative_regret(w, x); row['model_regret'] = r
            if abs(r - lo) > 1e-12: fail.append(f'{name}: lower end {lo} differs from the regret {r} of the returned model')
    elif lo > 0:
        fail.append(f'{name}: positive lower end without a returned model')
    row['known_model_regrets'] = []
    for kn in known:
        assert kn.min() >= 0 and exact_excess(L, c, kn) < 0
        kr = M.relative_regret(kn, x); row['known_model_regrets'].append(kr)
        if hi < kr: fail.append(f'{name}: upper end {hi} below the regret {kr} of the model {kn.tolist()} in the class')
    report['cases'].append(row)
    return out


# ---- 1. coefficient units
x1 = np.array([500., 0., 0.]); ref = None
for k in (1., 2. ** -40, 1e-10, 1e10, 1e155):
    out = run(f'coefficient unit {k:g}', np.eye(3) / k, k * np.array([.5, -.998, 0.]), x1)
    if out is None: continue
    lo, hi = out['relative_regret_LB'], out['relative_regret_UB']
    if not (lo <= 1e-12 and hi < .05): fail.append(f'coefficient unit {k:g}: bracket [{lo}, {hi}] must contain zero and lie below 5%')
    if k == 1.: ref = (lo, hi)
    elif ref is not None and max(abs(lo - ref[0]), abs(hi - ref[1])) > 1e-9: fail.append(f'coefficient unit {k:g}: bracket differs from unit 1')

# ---- 2. thin ellipsoids
c2 = np.ones(3)
for h in (252000., 1e6):
    L2 = np.array([[h, h, 0.], [0., 2., 0.], [0., 0., 2.]])
    known1 = (c2, np.array([.51, 1.49, 1.])) if h == 252000. else (c2,)
    run(f'thin ellipsoid {h:g}, whole budget on channel 1', L2, c2, x1, known=known1)
    run(f'thin ellipsoid {h:g}, plan optimal under the center', L2, c2, M.allocate(c2), known=(np.array([1.45, .55, 1.]),))

# ---- 3. a nearly singular factor
h3 = 1e13; L3 = np.array([[h3, h3 + 1., h3], [0., 2., .5], [0., 0., 2.]])
run('nearly singular factor 1e+13, whole budget on channel 1', L3, c2, x1, known=(c2,))
# check_model alone: a point outside the class in exact arithmetic that the floating-point norm puts inside
probe = np.array([0.37743394810041486, 1.3590012523903248, 1.2635647995092245])
fl = float(np.linalg.norm(L3 @ (probe - c2))); ex = float(exact_excess(L3, c2, probe))
assert fl <= 1 and ex > 0, 'the probe must be inside in floating point and outside in exact arithmetic'
if hasattr(R, 'check_model'):
    inside = R.check_model(L3, c2, x1, probe, M.value, M.allocate)[0]
    report['cases'].append(dict(case='check_model on an exterior point', model=probe.tolist(), float_region_norm=fl,
                                exact_squared_norm_minus_1=ex, accepted=bool(inside)))
    if inside: fail.append(f'check_model accepted a point outside the class (exact squared norm exceeds 1 by {ex:.3g})')
else:
    fail.append('the routine has no check_model'); report['cases'].append(dict(case='check_model on an exterior point', error='no check_model'))

report['failures'] = fail; report['pass'] = not fail
print(json.dumps(report, indent=1, default=float))
sys.exit(0 if not fail else 1)

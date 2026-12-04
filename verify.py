"""Check the reported counts and results against the saved results in results/.

Usage:
  python verify.py                                  check every saved result (a few seconds)
  python verify.py --electricity <folder>           also compare an electricity run from the raw data (scripts/run_electricity.py)
  python verify.py --fifty-channel <cases.json>     also compare the regenerated 50-channel cases (scripts/run_fifty_channel_cases.py)

Prints each check with PASS or FAIL and exits with status 1 if any check fails.
"""
import argparse
import csv
import json
import math
import sys
from decimal import Decimal
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import electricity as E

ROOT = Path(__file__).resolve().parent
RES = ROOT / 'results'
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--electricity'); ap.add_argument('--fifty-channel')
args = ap.parse_args()
failures = []


def report(ok, text):
    print(('PASS  ' if ok else 'FAIL  ') + text)
    if not ok:
        failures.append(text)


# ---------------------------------------------------------------- marketing: 926 flagged budgets, 101 missed by admitted refits
print('Marketing simulation (4,000 cell-blocks: 500 seed blocks in each of 8 cells)')
mk = pd.read_csv(RES / 'marketing' / 'blocks.csv')
report(len(mk) == 4000 and mk.groupby('cell').size().eq(500).all() and not mk.duplicated(['cell', 'block']).any()
       and set(mk.block) == set(range(1, 501)), f'{len(mk)} cell-blocks in {mk.cell.nunique()} cells, one row for each cell and seed block')
flag = mk.class_lower > 0.05
missed = flag & ~(mk.admitted_refit_max_regret > 0.05)
by = mk[flag].groupby('cell').size().to_dict(); miss_by = mk[missed].groupby('cell').size().to_dict()
report(int(flag.sum()) == 926 and by == {'xi0.2_prodA_hidden': 464, 'xi0.2_prodB_hidden': 462},
       f'{int(flag.sum())} recommended budgets flagged at the 5% tolerance (worst relative regret over the class above 5%): {by}')
report(int(missed.sum()) == 101 and miss_by == {'xi0.2_prodA_hidden': 51, 'xi0.2_prodB_hidden': 50},
       f'{int(missed.sum())} of them missed by the bootstrap refits that lie in the class (none of 100 x 6 refits above 5%): {miss_by}')
report(bool((mk.admitted_refit_max_regret <= mk.class_lower + 1e-12).all()),
       'no refit admitted by any region exceeds the reported class lower bound (an empirical comparison: each region\'s bound '
       'merges only the refits of its own specification)')

# ---------------------------------------------------------------- electricity: 2,200 of 68,420 flagged orders revised
print('\nElectricity replay (315 clients, 365 days of 2014)')
cd = pd.read_csv(RES / 'electricity' / 'client_days.csv.gz')
orders, fl = E.policies(cd)
report(len(cd) == 114975 and cd.client.nunique() == 315 and cd.date.nunique() == 365 and not cd.duplicated(['date', 'client']).any(),
       f'{len(cd):,} client-days, one row for each client and day')
report(int(fl['warning'].sum()) == 68420, f"{int(fl['warning'].sum()):,} orders flagged (worst-case regret above 5% of the fitted minimum penalty)")
report(int(fl['inside'].sum()) == 38064 and int((fl['warning'] & ~fl['inside']).sum()) == 30356
       and int((fl['positive'] & ~fl['inside']).sum()) == 30356,
       f"{int(fl['inside'].sum()):,} flagged orders optimal under an admitted model; the other {int((fl['warning'] & ~fl['inside']).sum()):,} "
       f"lie outside the interval of model-optimal orders, all with a positive guaranteed saving")
report(int(fl['material'].sum()) == 2200 and bool((~fl['material'] | fl['warning']).all()),
       f"{int(fl['material'].sum()):,} of {int(fl['warning'].sum()):,} flagged orders revised: the nearest model-optimal order guarantees a saving above 5%")
costs = E.daily_costs(cd)
saved_costs = pd.read_csv(RES / 'electricity' / 'daily_costs.csv')
dmax = max(float(np.max(np.abs(costs[c].to_numpy(float) - saved_costs[c].to_numpy(float)))) for c in saved_costs.columns[1:])
report(list(costs.date) == list(saved_costs.date) and dmax < 1e-6, f'daily mean penalties recomputed from the client-days match the saved daily file (largest difference {dmax:.1e})')
pc = pd.read_csv(RES / 'electricity' / 'paired_comparisons.csv')
names = {'keep': 'qr', 'project_positive': 'qr_positive', 'plugin_warning': 'qr_on_flag_plugin'}
for comparator, label in (('keep', 'keeping the learned order'), ('project_positive', 'revising every flagged order with a positive guaranteed saving'),
                          ('plugin_warning', 'switching to the plug-in order on every flagged order')):
    delta = saved_costs.project_5.to_numpy() - saved_costs[comparator].to_numpy()
    lo, hi = E.paired_interval(delta)
    row = pc[(pc.panel == 'portugal') & (pc.proposed == 'qr_material') & (pc.comparator == names[comparator]) & (pc.block == 'moving') & (pc.length == 28)].iloc[0]
    report(abs(delta.mean() - row.mean_delta) < 1e-9 and abs(lo - row.lower) < 1e-6 and abs(hi - row.upper) < 1e-6,
           f'selective rule minus {label}: {delta.mean():.2f} [{lo:.2f}, {hi:.2f}] per client-day (28-day moving blocks)')
blanket = saved_costs.plugin_warning.to_numpy() - saved_costs.keep.to_numpy()
lo, hi = E.paired_interval(blanket)
report(lo > 0, f'switching on every flagged order minus keeping the learned order: {blanket.mean():.2f} [{lo:.2f}, {hi:.2f}] '
              f'(recomputed from the saved daily costs; the interval lies above zero)')
circ = pc[(pc.panel == 'portugal') & (pc.proposed == 'qr_material') & (pc.comparator == 'qr') & (pc.block == 'circular') & (pc.length == 28)]
delta = saved_costs.project_5.to_numpy() - saved_costs.keep.to_numpy()
lo, hi = E.paired_interval(delta, circular=True)
report(len(circ) == 1 and abs(lo - circ.lower.iloc[0]) < 1e-6 and abs(hi - circ.upper.iloc[0]) < 1e-6 and lo < 0 < hi,
       f'sensitivity, circular 28-day blocks, selective rule minus keeping the learned order: [{lo:.2f}, {hi:.2f}], recomputed and equal to the saved interval')
if args.electricity:
    reg = pd.read_csv(Path(args.electricity) / 'client_days.csv.gz')
    same_keys = list(reg.date) == list(cd.date) and list(reg.client) == list(cd.client)
    diff = max(float(np.max(np.abs(reg[c].to_numpy(float) - cd[c].to_numpy(float)))) for c in cd.columns[2:]) if same_keys else math.inf
    report(same_keys and diff < 1e-6, f'electricity run from the raw data matches the saved client-days (largest difference {diff:.1e})')
    s = json.load(open(Path(args.electricity) / 'summary.json'))
    report(s['flagged'] == 68420 and s['revised_by_selective_rule'] == 2200, f"its counts: {s['revised_by_selective_rule']:,} of {s['flagged']:,}")
    k = s['paired_comparisons']['selective_minus_keep']
    row = pc[(pc.panel == 'portugal') & (pc.proposed == 'qr_material') & (pc.comparator == 'qr') & (pc.length == 28)].set_index('block')
    report(abs(k['moving_28_lower'] - row.lower['moving']) < 1e-6 and abs(k['moving_28_upper'] - row.upper['moving']) < 1e-6
           and abs(k['circular_28_lower'] - row.lower['circular']) < 1e-6 and abs(k['circular_28_upper'] - row.upper['circular']) < 1e-6,
           'its moving-block and circular-block intervals for the selective rule minus keeping the learned order equal the saved ones')

# ---------------------------------------------------------------- the two 50-channel cases and their design
print('\n50-channel budget review (500 locations, noisy measure of baseline demand)')
geo = pd.read_csv(RES / 'fifty_channel' / 'geography.csv', float_precision='round_trip')   # exact decimal-to-binary reading
case = {s: geo[geo.key == f'2026112500_500_{s}_proxy'].iloc[0] for s in ('unrelated', 'justified')}
u, j = case['unrelated'], case['justified']
report(u.state5 == 'switch' and math.floor(1e4 * u.lb) / 100 == 5.09,
       f'productivity unrelated to inherited shares: the proposed transfer guarantees at least {math.floor(1e4 * u.lb) / 100:.2f}% (lower bound {u.lb:.7f})')
report(j.state5 == 'ruled_out' and math.ceil(1e4 * j.ub) / 100 == 0.65,
       f'productivity justifies the inherited shares: no transfer within the cap can guarantee more than {math.ceil(1e4 * j.ub) / 100:.2f}% (upper bound {j.ub:.7f})')
sheets = {s: list(csv.DictReader(open(RES / 'fifty_channel' / f'budget_{s}_usd.csv'))) for s in ('unrelated', 'justified')}
CENT = Decimal('0.01')
ok = True
for s, rows in sheets.items():
    start = [Decimal(r['starting_budget_USD']) for r in rows]; appr = [Decimal(r['approved_budget_USD']) for r in rows]
    change = [Decimal(r['approved_change_USD']) for r in rows]
    ok &= len(rows) == 50 and len({r['channel'] for r in rows}) == 50                       # one row for each channel
    ok &= all(x == x.quantize(CENT) for x in start + appr + change)                         # whole cents
    ok &= all(b - a == c for a, b, c in zip(start, appr, change))                           # recorded change = approved - starting
    ok &= all(2 * b >= a and 2 * b <= 3 * a for a, b in zip(start, appr))                   # half to one and a half times the start
    ok &= sum(start) == sum(appr) == Decimal('1000000')                                     # the total is kept
    ok &= sum(max(b - a, Decimal(0)) for a, b in zip(start, appr)) <= Decimal('100000')     # at most 10% of the budget moves
moved = -sum(Decimal(r['approved_budget_USD']) - Decimal(r['starting_budget_USD']) for r in sheets['unrelated'] if r['group'] == 'Legacy ten')
ok &= all(Decimal(r['approved_budget_USD']) == Decimal(r['starting_budget_USD']) for r in sheets['justified'])
ok &= abs(float(moved) / 1e6 - (u.legacy_before - u.legacy_proposed)) < 1e-6 and f'{moved:,.0f}' == '100,000'
report(ok, f'dollar sheets on a $1,000,000 budget: ${moved:,.2f} (about $100,000) moves from the ten legacy channels as in the case record; '
           f'every amount in whole cents, every change equal to approved minus starting, every channel within its caps; no change in the second case')
d = geo[(geo.baseline == 'proxy') & (geo.locations == 500) & (geo.structure == 'unrelated')]
sw = int((d.state5 == 'switch').sum()); poss = int((d.oracle_capped_gain > 0.05).sum())
report(len(d) == 40 and sw == 4 and poss == 40 and int((d.state5 == 'undetermined').sum()) == 36,
       f'the first case is one of {len(d)} such portfolios; all {poss} allowed a capped transfer gaining more than 5% under the simulated truth; '
       f'the audit supported a transfer in {sw} of {len(d)} portfolios and left {int((d.state5 == "undetermined").sum())} comparisons open')
report(f'{100 * d.policy_gain5.mean():.2f}' == '0.83' and f'{100 * d.nominal_gain.mean():.2f}' == '7.94',
       f'mean true gain {100 * d.policy_gain5.mean():.2f}% of the optimum when approving only supported transfers, {100 * d.nominal_gain.mean():.2f}% when always adopting the fitted allocation')
d1 = pd.read_csv(RES / 'fifty_channel' / 'decisions.csv'); d2 = pd.read_csv(RES / 'fifty_channel' / 'concentration.csv')
stages = [d1[d1.loss_budget == 'F'], d2[d2.loss_budget == 'F'], geo]
sizes = [s.groupby('baseline').size().to_dict() for s in stages]
report(len(d1) == 2304 and len(d2) == 4608 and len(geo) == 720 and [set(z.values()) for z in sizes] == [{384}, {768}, {240}],
       f'three stages, F budget: {sizes[0]["hidden"]}, {sizes[1]["hidden"]} and {sizes[2]["hidden"]} decisions in each of the baseline conditions {sorted(sizes[0])}')
pool = pd.concat(stages); hid = pool[pool.baseline == 'hidden']; obs = pool[pool.baseline != 'hidden']
sw_h = hid[hid.state2 == 'switch']; sw_o = obs[obs.state2 == 'switch']
report(len(hid) == 1392 and len(sw_h) == 126 and int((sw_h.policy_gain2 < 0).sum()) == 71 and int((hid.state5 == 'switch').sum()) == 0,
       f'baseline hidden: transfers approved at the 2% threshold in {len(sw_h)} of {len(hid):,} decisions, none at 5%, and {int((sw_h.policy_gain2 < 0).sum())} of them lost true contribution')
report(len(obs) == 2784 and len(sw_o) == 299 and int((sw_o.policy_gain2 < 0).sum()) == 0 and int((obs.state5 == 'switch').sum()) == 84
       and bool(((pool.state5 != 'switch') | (pool.state2 == 'switch')).all()),
       f'baseline measured or observed exactly: {len(sw_o)} of {len(obs):,} at 2%, {int((obs.state5 == "switch").sum())} of them also at 5%, '
       f'{int((sw_o.policy_gain2 < 0).sum())} lost true contribution; every 5% approval is also a 2% approval')

# ---------------------------------------------------------------- near-minimax replacement (Online Supplement S13)
print('\nPrespecified replacement evaluation (800 fresh panels per cell, three class radii)')
rp = json.load(open(RES / 'replacement' / 'summary.json'))['conditions']
jobs = sum(c['failure_causes']['gap_status'].get('near_minimax', 0) for c in rp.values())
report(len(rp) == 24 and all(c['denominators']['evaluable_pairs'] == 800 and c['denominators']['missing_pairs'] == 0 for c in rp.values()) and jobs == 19200,
       f'{len(rp)} cell and radius conditions of 800 panels; {jobs:,} class evaluations met the 0.0025 gap target')
hc = sorted(k for k in rp if 'hidden' in k and k.endswith('rho=1.0'))
con = [rp[k]['primary_contrast_selected_minus_plugin_policy'] for k in hc]; ubc = [rp[k]['model_relative_upper_bound_change']['mean'] for k in hc]
report(len(hc) == 4 and all(x['ci95'][0] > 0 for x in con) and all(u < 0 for u in ubc)
       and f"{100 * min(x['mean'] for x in con):.2f}" == '0.06' and f"{100 * max(x['mean'] for x in con):.2f}" == '1.10',
       f"primary class, hidden-baseline cells: replacement lowered the mean audited upper bound in all {len(hc)} and raised mean true regret by "
       f"{100 * min(x['mean'] for x in con):.2f} to {100 * max(x['mean'] for x in con):.2f} percentage points, every interval above zero")
oc = sorted(k for k in rp if 'oracle' in k and k.endswith('rho=1.0'))
kept = sum(rp[k]['retention']['unconditional_selected_is_fitted_plugin']['count'] for k in oc); of = sum(rp[k]['retention']['unconditional_selected_is_fitted_plugin']['of'] for k in oc)
report(kept == 3199 and of == 3200, f'primary class, oracle cells: the incumbent was kept in {kept:,} of {of:,} panels')

if args.fifty_channel:
    r = json.load(open(args.fifty_channel))
    # Bounds are compared within an absolute 1e-12, because a different BLAS kernel can change the last digits. The decisions
    # and the displayed percentages (lower bound rounded down, upper bound rounded up) must agree exactly.
    close = all(math.isclose(r[s][k], float(case[s][k]), rel_tol=0.0, abs_tol=1e-12) for s in ('unrelated', 'justified') for k in ('lb', 'ub'))
    same = all(r[s]['state5'] == case[s].state5 for s in ('unrelated', 'justified'))
    shown = (math.floor(1e4 * r['unrelated']['lb']) == math.floor(1e4 * u.lb) and math.ceil(1e4 * r['justified']['ub']) == math.ceil(1e4 * j.ub))
    worst = max(abs(r[s][k] - float(case[s][k])) for s in ('unrelated', 'justified') for k in ('lb', 'ub'))
    report(close and same and shown, f'the regenerated cases reproduce the decisions and displayed bounds, with unrounded differences within tolerance (largest {worst:.1e})')

print(f"\n{'All checks pass' if not failures else str(len(failures)) + ' check(s) FAIL'}")
sys.exit(1 if failures else 0)

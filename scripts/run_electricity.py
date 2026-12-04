"""Electricity replay: decisions for every client-day of 2014 from the daily loads, then counts and paired comparisons.

Usage: python scripts/run_electricity.py <daily_kwh.csv> <output folder>

Writes client_days.csv.gz (one row per client and day), daily_costs.csv (mean realized penalty per day for each rule) and
summary.json (the warning counts and the paired comparisons of the selective rule, with 28-day moving-block intervals and,
for the comparison with keeping the learned order, the circular-block sensitivity interval).
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import electricity as E

daily_path, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
daily = pd.read_csv(daily_path, index_col=0, parse_dates=True)
clients = E.eligible_clients(daily)
frames = []
for k, c in enumerate(clients, 1):
    frames.append(E.client_days(daily[c].astype(float), c))
    if k % 50 == 0:
        print(f'{k} of {len(clients)} clients', flush=True)
df = pd.concat(frames, ignore_index=True)
df.to_csv(os.path.join(out, 'client_days.csv.gz'), index=False, float_format='%.17g', compression='gzip')
costs = E.daily_costs(df)
costs.to_csv(os.path.join(out, 'daily_costs.csv'), index=False)
_, flags = E.policies(df)
summary = dict(clients=len(clients), days=int(df.date.nunique()), client_days=len(df),
               flagged=int(flags['warning'].sum()), flagged_inside_optimal_interval=int(flags['inside'].sum()),
               flagged_outside_optimal_interval=int((flags['warning'] & ~flags['inside']).sum()),
               flagged_outside_with_positive_saving=int((flags['positive'] & ~flags['inside']).sum()),
               revised_by_selective_rule=int(flags['material'].sum()), paired_comparisons={})
for comparator in ('keep', 'project_positive', 'plugin_warning'):
    delta = costs.project_5.to_numpy() - costs[comparator].to_numpy()
    lo, hi = E.paired_interval(delta)
    summary['paired_comparisons']['selective_minus_' + comparator] = dict(mean=float(delta.mean()), moving_28_lower=float(lo), moving_28_upper=float(hi))
delta = costs.project_5.to_numpy() - costs.keep.to_numpy()
lo, hi = E.paired_interval(delta, circular=True)          # sensitivity analysis: circular 28-day blocks
summary['paired_comparisons']['selective_minus_keep']['circular_28_lower'] = float(lo)
summary['paired_comparisons']['selective_minus_keep']['circular_28_upper'] = float(hi)
json.dump(summary, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
print(json.dumps(summary, indent=1))

"""Regenerate the two 50-channel cases of the managerial example from their seed.

Both cases use seed 2026112500, 500 locations and the noisy external measure of baseline demand. In the first, channel
productivity is unrelated to the inherited spending shares; in the second it justifies them. The script prints the lower
bound on the guaranteed gain of the proposed transfer (rounded down) and the upper bound on the best guaranteed gain of any
transfer within the cap (rounded up), as percentages of each model's optimal media contribution.

Usage: python scripts/run_fifty_channel_cases.py [output.json]   (a few seconds; the output folder is created if needed)
"""
import json
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit.fifty_channel import review

res = review(2026112500, 500, 'proxy')
for k, v in res.items():
    print(f"{k:9s}  state at 5%: {v['state5']:10s}  lower bound {math.floor(1e4 * v['lb']) / 100:.2f}%  "
          f"upper bound {math.ceil(1e4 * v['ub']) / 100:.2f}%  (lb {v['lb']:.10f}, ub {v['ub']:.16f})")
u = res['unrelated']
print(f"transfer out of the ten legacy channels: {100 * (u['legacy_share_before'] - u['legacy_share_proposed']):.4f}% of the budget")
if len(sys.argv) > 1:
    out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1)

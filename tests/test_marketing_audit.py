"""Worked marketing audit: regenerate one simulated block from its seeds, audit it, and compare with the saved values.

Usage: python tests/test_marketing_audit.py      (about 15 seconds)
Input: tests/marketing_worked_input.json. Expected output: tests/marketing_expected_output.json.
The budget is compared to 1e-6 and the regret bounds to 1e-6 in absolute terms; the counts and decisions must be equal.
"""
import json
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from audit.marketing import audit_block

inp = json.load(open(HERE / 'marketing_worked_input.json'))
exp = json.load(open(HERE / 'marketing_expected_output.json'))
got = audit_block(inp['cell'], inp['data_seed'], inp['bootstrap_seed'], inp['refits'], inp['tolerance'])
checks = [
    ('selected specification', got['selected_specification'] == exp['selected_specification'], got['selected_specification']),
    ('recommended budget', max(abs(a - b) for a, b in zip(got['recommended_budget'], exp['recommended_budget'])) < 1e-6, got['recommended_budget']),
    ('class lower bound on the worst relative regret', abs(got['class_lower'] - exp['class_lower']) < 1e-6, got['class_lower']),
    ('class upper bound', abs(got['class_upper'] - exp['class_upper']) < 1e-6, got['class_upper']),
    ('every specification bracket', all((g is None) == (e is None) and (g is None or (abs(g['lower'] - e['lower']) < 1e-6 and abs(g['upper'] - e['upper']) < 1e-6))
                                        for g, e in ((got['per_specification'][s], exp['per_specification'][s]) for s in exp['per_specification'])), ''),
    ('admitted bootstrap refits', got['admitted_refits'] == exp['admitted_refits'], got['admitted_refits']),
    ('largest relative regret among them', abs(got['admitted_refit_max_regret'] - exp['admitted_refit_max_regret']) < 1e-6, got['admitted_refit_max_regret']),
    ('flagged at 5%, and missed by the admitted refits', got['flagged'] == exp['flagged'] and got['missed_by_admitted_refits'] == exp['missed_by_admitted_refits']
     and got['state'] == ('challenger' if exp['flagged'] else got['state']),
     f"flagged {got['flagged']} (state {got['state']}), missed {got['missed_by_admitted_refits']}"),
]
for name, ok, val in checks:
    print(('PASS  ' if ok else 'FAIL  ') + f'{name}: {val}')
bad = [c for c in checks if not c[1]]
print('All checks pass' if not bad else f'{len(bad)} check(s) FAIL')
sys.exit(1 if bad else 0)

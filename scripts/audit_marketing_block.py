"""Regenerate one marketing panel from its seeds and run its relative-regret search and admitted bootstrap comparison.

Usage: python scripts/audit_marketing_block.py <cell> <data seed> <bootstrap seed> [output.json]
Example: python scripts/audit_marketing_block.py xi0.2_prodA_hidden 1855833920 2667952345
The seeds of every block are in results/marketing/blocks.csv. One block takes 15 seconds to 2 minutes.

The lower bound printed here is the relative regret of the admitted model that this search returns. The saved lower
bound in blocks.csv also merged admitted models found by the study's other calculations, so it can be slightly higher. Use the
saved bounds to reproduce the reported counts.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit.marketing import audit_block

cell, data_seed, boot_seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
res = audit_block(cell, data_seed, boot_seed)
text = json.dumps(res, indent=1)
if len(sys.argv) > 4:
    out = Path(sys.argv[4]); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + '\n')
print(text)

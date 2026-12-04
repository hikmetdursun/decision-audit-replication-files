# Decision audit framework: replication files

This repository reproduces the principal counts and selected examples in the paper *A Decision Audit Framework for Predictively Compatible Models*.

The paper audits a supplied action across the models admitted by a prespecified predictive fit criterion. The audit reports two things:
- the worst-case regret of keeping the recommendation;
- the expected gain that a revision is guaranteed to deliver under every admitted model.

The repository covers both applications in the paper.
- **Marketing budget allocation.** A simulation study.
- **Day-ahead electricity purchasing.** A replay on public consumption data.

The repository is deliberately small. It holds code for the electricity replay and the worked marketing cases, the saved results that the paper's counts come from, and checks that compare the two. The public input data and their terms are described in [`data/SOURCES.md`](data/SOURCES.md).

## Requirements

- Python 3.12. The package was tested with Python 3.12.3.
- `pip install -r requirements.txt`, which installs numpy 2.3.5, scipy 1.17.0 and pandas 2.2.3. Nothing else is needed.

Other versions will usually work. The linear programs (HiGHS, through SciPy) and the floating-point bisections can differ in the last digits across versions.

## Quick check (a few seconds)

```
python verify.py
```

The script recounts the reported quantities from the saved results in `results/` and prints one line per check. It covers:
- **Marketing.** 926 flagged budgets, and 101 of them missed by the bootstrap refits that lie in the admitted class.
- **Electricity.** 68,420 flagged orders and 2,200 revisions, the partition of the flagged orders, the paired cost comparisons with their 28-day moving-block intervals, and the circular-block sensitivity interval, which it recomputes and compares with the saved one.
- **Managerial example.** The two 50-channel cases and the design they come from.
- **50-channel stages.** The number of decisions in each of the three stages under the F budget, and the transfers approved at the 2% threshold with their true outcomes.
- **Replacement evaluation.** The 19,200 class evaluations of the near-minimax replacement study and its primary contrasts.

## Regenerating the results

| What | Where in the paper | Command | Time | Starts from |
|---|---|---|---|---|
| Electricity decisions for every client-day, the 68,420 flagged orders, the 2,200 revisions, the paired comparisons with 28-day moving-block intervals and the circular-block sensitivity interval | Sections 7 and 9, Online Supplement S11 | the three commands below | under a minute | the public UCI file |
| One flagged marketing budget that the admitted refits miss, regenerated and audited | Abstract, Sections 1, 6.3 and 9 | `python tests/test_marketing_audit.py` | about 10 s | the block's two seeds |
| Regenerates one marketing panel and runs its relative-regret search and admitted bootstrap comparison | | `python scripts/audit_marketing_block.py <cell> <data seed> <bootstrap seed>` | under a minute | seeds in `results/marketing/blocks.csv` |
| The two 50-channel cases: a guaranteed gain of at least 5.09%, and no capped transfer able to guarantee more than 0.65% | Section 8, Online Supplement S12 | `python scripts/run_fifty_channel_cases.py work/fifty.json`, then `python verify.py --fifty-channel work/fifty.json` | about 3 s | the simulation seed |
| The relative-regret search gives the same bracket when the budget and saturation scale change units together, from 5 × 10⁻¹³ to 10⁹ | Online Supplement S3.4 | `python tests/test_scale_invariance.py` | about 2 min | built-in test problems |
| The relative-regret search returns only admitted models and valid upper bounds when the coefficients change units and on thin or nearly singular regions | Online Supplement S3.4 | `python tests/test_numerical_controls.py` | about 10 s | built-in test problems |

### Electricity, from the raw data

1. Download `electricityloaddiagrams20112014.zip` from https://doi.org/10.24432/C58C86. `data/SOURCES.md` gives the checksum of the copy used.
2. Run the three commands:

```
python scripts/build_daily_load.py electricityloaddiagrams20112014.zip work/daily_kwh.csv
python scripts/run_electricity.py work/daily_kwh.csv work/electricity
python verify.py --electricity work/electricity
```

The last command compares the regenerated decisions with the saved ones value by value, repeats the counts, and compares the regenerated moving-block and circular-block intervals with the saved ones. The scripts create their output folders.

## What the electricity scripts do

**Daily loads.** `build_daily_load.py` sums each client's 15-minute readings into daily kWh.

**Eligible clients.** `run_electricity.py` keeps the 315 clients whose every daily total in 2012 and 2013 is positive.

**Fitted model.** For each client, the demand forecast for day *d* is a least-squares regression on an intercept, the loads of days *d*−1 and *d*−7, and a weekend indicator. It is fitted on 15 January 2012 to 31 December 2013. Its residuals define a common error distribution.

**Learned order.** The order is set by linear quantile regression on the same features, at the newsvendor fractile 3/4. Excess costs 1 per kWh and shortfall costs 3.

**Admitted models.** These are the regression coefficients whose training sum of squares exceeds the least-squares value by at most 1% (η = 0.01). On each day they give an interval of admitted mean demands around the fitted mean.

**Audit of each 2014 order.** For each order the script computes:
- its worst-case regret over the admitted means;
- the interval of orders that are optimal under some admitted mean;
- the expected saving guaranteed by projecting the order onto that interval. An order inside the interval stays in place. An order outside moves to the nearer endpoint.

Regret and saving are divided by the fitted model's minimum expected penalty.

**Flags and revisions.** An order is flagged when its worst-case regret exceeds 5%. The selective rule revises it when the guaranteed saving exceeds 5%.

**Replay.** Realized penalties are computed with the observed loads for four rules:
- keeping the learned order;
- the selective rule;
- revising every flagged order with a positive guaranteed saving;
- switching to the plug-in order on every flagged order.

The paired comparisons use a moving-block bootstrap of the 365 days, with 28-day blocks, 2,000 draws and seed 20261111. Each draw moves all clients together. A circular-block version of the same bootstrap, which wraps the year so that every day has the same expected weight, gives the sensitivity interval for the selective rule against keeping the learned order (`paired_interval(..., circular=True)` in `audit/electricity.py`).

The code implements this study. With its 717 training residuals the newsvendor quantile is unique, and one quantile serves both ends of the interval of optimal orders. A sample whose size times the fractile 3/4 is an integer would need the full set of optimal orders.

## What the marketing code does

`audit/marketing.py` generates one simulated panel: 20 geographic units, 156 weeks and three channels. It includes adstock, logarithmic saturation and a common factor that drives both spending and demand.

**Fits and recommendation.** The code fits six baseline specifications with nonnegative media effects. The recommended budget is the optimal budget of the specification with the smallest validation error.

**Admitted class.** Each specification admits nonnegative media coefficients within its F cutoff. The class is the union of the six regions. Section 5.1 of the paper gives the assumptions for a 95% confidence interpretation.

**Audit bracket.** `audit/regret.py` brackets the worst relative regret of the recommendation over each region by a relative-regret search. The lower bound is the relative regret of an explicit admitted model. Before using that model, the routine checks in the caller's units that it is nonnegative and inside the region, with the squared region norm evaluated exactly in rational arithmetic, and it recomputes its regret with the model's optimal budget. The upper bound comes from a branch and bound over the budget simplex with a Lipschitz cover. Its bounds on the support function hold for every nonnegative multiplier of the sign constraints, so they do not depend on how accurately the faces of the region are computed. A test that neither bound decides leaves the bracket where it is, and the comparison stays open. Relative regret does not depend on the units of the coefficients, so the routine first divides them by a power of two that brings the region to unit size. The cover places its grid anchors at exact dyadic points of the unit simplex, u = z / C, and keeps a cell when u₁ + u₂ < 1, so its cells do not depend on the units of the budget. At the study budget of 500 it selects the same cells as the study calculations, whose criterion is z₁ + z₂ < C − 10⁻¹². `tests/test_scale_invariance.py` checks the search at eight budget scales, and `tests/test_numerical_controls.py` checks it when the coefficients change units and on thin or nearly singular regions.

**Bootstrap comparison.** The comparison refits all six specifications on 100 resamples of whole units. It keeps the refits that lie in the class.

**Flagged and missed budgets.** A recommended budget is flagged, a challenger, when the class lower bound exceeds 5%. It has a completed bound when the class upper bound is below 5%, and the comparison is unresolved otherwise (`state` in the output of `audit_block`). The bootstrap misses a flagged budget when no refit admitted by any region of the class has a relative regret above 5%.

The full simulation behind `results/marketing/blocks.csv` ran this audit on 4,000 cell-blocks: 500 seed blocks, each generating one panel in each of 8 design cells. It also ran other analyses that this repository does not repeat, which took several hours. The seeds regenerate each panel, its fitted allocation, the relative-regret search and the admitted bootstrap comparison. The saved lower bounds also include admitted models found by the study's other calculations in Sections 5.2 and 5.3 of the paper: models at the ends of each channel's range of optimal spending, the search on unnormalized regret, and the bootstrap and ridge refits of each region's own specification that lie in that region. A refit of one specification that lies only in another specification's region enters neither region's bound, so the comparison of the class lower bound with the admitted bootstrap is an empirical result. Use the saved bounds to reproduce the reported counts.

For this reason `scripts/audit_marketing_block.py` can return a lower bound slightly below the saved one. Version 1.0.1 of the search was run on all 4,000 cell-blocks. The saved bound is higher by more than 10⁻⁹ in 1,310 of them and by more than 10⁻⁶ in 203. The largest difference is in block 228 of `xi0.8_prodA_oracle`, where the search returns 0.000133 against the saved 0.000137. The search alone gives the saved state at the 5% tolerance in every cell-block: 926 challengers and 3,074 completed bounds.

## What the 50-channel code does

`audit/fifty_channel.py` generates the 500-location design for one seed. Ten randomly chosen legacy channels receive 60% of expected historical spending. Channel productivity is either unrelated to the inherited shares or justified by them, and baseline demand is measured with noise.

**Feasible transfers.** A transfer keeps the total, moves at most 10% of the budget, and keeps every channel between half and one and a half times its starting spend.

**Audit.** The audit returns two bounds, both relative to each admitted model's optimal media contribution:
- a lower bound on the gain the proposed transfer guarantees across the admitted models;
- an upper bound on the best gain any feasible transfer can guarantee.

**The upper bound.** Each admitted model in a finite list gives an upper bound by concavity. The list holds each region's anchor and the selected fit when it is admitted. The bound for one model is the gain of its capped allocation plus the best linear improvement from that allocation. The module's docstring gives the formula.

**Dollar sheets.** The sheets in `results/fifty_channel/` express the two cases on a $1,000,000 budget in whole cents, with every amount inside its channel's caps. `verify.py` checks every amount, every recorded change and every cap.

**Regenerated bounds.** `verify.py --fifty-channel` compares the regenerated bounds with the saved ones within an absolute 10⁻¹², because a different numerical library kernel can change the last digits. The two decisions and the displayed percentages must agree exactly.

## License

The code is released under the MIT license (`LICENSE`). The saved results in `results/` are released under CC BY 4.0 to the extent of the rights held in them (`results/LICENSE.md`). The input data keep their own terms, given in [`data/SOURCES.md`](data/SOURCES.md). `CITATION.cff` gives the citation for this version.

## Saved results (data dictionary)

### `results/marketing/blocks.csv`

One row per cell-block, that is, one simulated panel of one design cell, 4,000 rows. `verify.py` uses `cell`, `class_lower` and `admitted_refit_max_regret`.
- `cell`: the cell. `xi0.2` and `xi0.8` give the spending-noise level, `prodA` and `prodB` the true productivities (0.30, 0.35, 0.40) and (0.15, 0.35, 0.55), and `hidden` or `oracle` whether baseline demand is hidden or measured exactly.
- `block`: the seed block, 1 to 500. The same seed block generates one panel in each of the eight cells.
- `data_seed`, `bootstrap_seed`: the seeds that regenerate the block.
- `selected_specification`, `budget_1` to `budget_3`: the recommendation. The total budget is 500.
- `class_lower`, `class_upper`: the bracket for the worst relative regret over the admitted class. Every lower bound is the relative regret of a saved admitted model, checked to within 10⁻¹².

  In block 69 of `xi0.8_prodA_oracle`, the merged lower bound of specification `harm2` is 0.000147, the largest regret that its saved models attain, rather than the search's last bisection threshold. The class lower bound in this file is 0.000150, and regenerating the block with `scripts/audit_marketing_block.py` gives 0.000150 as well. The block is far below the 5% tolerance.
- `admitted_refits`, `admitted_refit_max_regret`: the number of bootstrap refits that lie in some region of the class, and the largest relative regret among them.
- `true_relative_regret`: the relative regret of the recommendation under the true coefficients.

### `results/electricity/client_days.csv.gz`

One row per client and day of 2014, 114,975 rows. Loads and orders are in kWh, regret and saving as fractions of the fitted minimum expected penalty. The file was computed with the study's original code from the daily loads, and `scripts/run_electricity.py` reproduces it exactly from the raw data.
- `load`: the observed load.
- `mean`, `mean_low`, `mean_high`: the fitted mean and the range of admitted means.
- `order_learned`, `order_plugin`: the learned order and the fitted model's optimal (plug-in) order.
- `order_low`, `order_high`: the interval of orders that are optimal under some admitted mean.
- `worst_regret`: the worst-case regret of the learned order.
- `guaranteed_saving`: the guaranteed expected saving of the nearest revision.

### `results/electricity/daily_costs.csv`

The mean realized penalty per day over the 315 clients for each rule, and the number of changed orders per day. This file and `paired_comparisons.csv` are the study's original saved results.
- `keep`: keeping the learned order.
- `project_5`: the selective rule.
- `project_positive`: revising every flagged order with a positive guaranteed saving.
- `plugin_warning`: switching to the plug-in order on every flagged order.

### `results/electricity/paired_comparisons.csv`

The selective rule (`qr_material`) minus each comparator, with 95% bootstrap intervals.
- **Comparators.**
  - `qr`: keeping the learned order;
  - `qr_positive`: revising every flagged order with a positive guaranteed saving;
  - `qr_on_flag_plugin`: switching to the plug-in order on every flagged order;
  - `plugin`: the plug-in order every day;
  - `halfway`: a fixed move halfway from the learned order to the plug-in order.
- **Block settings.** Moving and circular blocks of 14, 28 and 56 days. The primary intervals use moving 28-day blocks, and the circular rows are a sensitivity analysis.
- **Panels.** `portugal` is the replay above. `external` is the secondary check on national load, kept as saved results only (see [`data/SOURCES.md`](data/SOURCES.md)).

### `results/fifty_channel/decisions.csv`, `concentration.csv` and `geography.csv`

The decisions of the three stages of the 50-channel study (Online Supplement S12), one row per decision. `decisions.csv` (2,304 rows) holds the initial stage, `concentration.csv` (4,608 rows) the concentration designs, and `geography.csv` (720 rows) the geographic design: 40 seeds, 20, 100 or 500 locations, unrelated or justified productivity, and three baseline measurements. The first two files include both loss budgets (`loss_budget` is `F` or `onepct`, the practical sensitivity), and `geography.csv` uses the F budget. Under the F budget the stages contribute 384, 768 and 240 decisions to each of the three baseline conditions (`baseline` is `hidden`, `oracle` or `proxy`). Rows that share a `seed` reuse the same simulated history.
- `n_regions`, `n_empty`: the number of specification regions and how many of them are empty.
- `lb`, `ub`: the bounds on the common gain.
- `state5`: the decision at the 5% threshold. `switch` means approve, `ruled_out` means retain, and `undetermined` means the bounds span the threshold.
- `state2`, `policy_gain2`: the same at the 2% threshold.
- `policy_gain5`: the true gain of the 5% rule.
- `nominal_gain`: the true gain of always adopting the fitted allocation.
- `oracle_capped_gain`: the best capped gain under the true coefficients.

### `results/fifty_channel/budget_*_usd.csv`

The two cases on a $1,000,000 budget: the starting budget, the approved budget and the change for each channel.

### `results/replacement/summary.json`

The prespecified evaluation of near-minimax replacement (Online Supplement S13): 800 fresh panels in each of the eight design cells, audited at three class radii, 19,200 class evaluations. `conditions` has one entry per cell and radius, keyed `<cell>|rho=<radius>`, where `rho` multiplies each region's squared radius and `rho=1.0` is the primary class. In each entry:
- `selected` is the allocation that the replacement loop returned, and `plugin_policy` is the incumbent, the validation-selected fitted allocation;
- `primary_contrast_selected_minus_plugin_policy`: the mean change in true relative regret, with its 95% percentile interval from 2,000 panel resamples (`resample_seed`);
- `model_relative_upper_bound_change`: the matching change in the audited upper bound on worst-case regret;
- `failure_causes.gap_status`: `near_minimax` when the returned allocation's audited upper bound lay within 0.0025 of the lower bound on the smallest worst case;
- `retention`, `class_attainability`, `plugin_state`: how often the incumbent was kept, and the class and incumbent states at tolerances 0.02, 0.05 and 0.10;
- `descriptive_subsets_of_primary_contrast`: the contrast among panels whose action changed and by the incumbent's state, described in the supplement as state-conditioned contrasts;
- `secondary_incumbents`: the contrasts for the other incumbents.

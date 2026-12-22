# When does adding a forecast change a shared Bitcoin hedge?

CS 487/687, Fall 2026 · Code and reproducible evidence for the six-page course report

Three hypothetical clients authorize the same signed Bitcoin trade. One owns one ETH, one owes one ETH, and the third tracks a small share of leveraged funds' net Bitcoin futures position. The desk trades before the latest count is public. The question is when an additional forecast can change the decision and how that change affects realized risk.

**Why take the maximum first?** The accounts are separate. Lower risk for one client cannot offset greater exposure for another. The desk prioritizes the most exposed client in each week. We average those weekly maxima so each Wednesday counts once, even when the time to publication varies. Reporting the mean across all three clients makes the trade-off visible.

**Start with the [executed Jupyter notebook](cs487_hedge.ipynb).** It works through January 8, 2025 from the public long and short counts to the fitted ridge correction, calibrated position range, 0.032 BTC group order and later risk. Section 3 scores the January 8 trades using both measures. Section 5 calculates both averages from the three client scores each week. The notebook also compares January 15 with January 8, reconstructs the two order changes on November 13, 2024 and recalculates paired intervals for the 252-week replay. GitHub displays the saved outputs without running Python.

## Run offline

Use Python 3.11 or later with NumPy available to that interpreter. The release checks used Python 3.12.13 and NumPy 2.5.5. After installing NumPy, none of these commands needs network access. Use a fresh virtual environment if appropriate.

```sh
python -m pip install -r requirements.txt
python -I -B example.py
python -I -B reproduce.py --out replay
```

Use a new directory after each run or omit `--out replay` for a temporary directory. A successful run ends with **All replay checks passed**. In the named directory, `verified.json` reports the results and file counts. To regenerate the planning curves in the paper, use `python -I -B example.py --tex curves.tex` with a new output filename.

For an interactive session, open the notebook from this folder with Jupyter and select a kernel with NumPy installed. Jupyter itself is optional for the command-line replay. Preserve the archived line endings. Several stages verify SHA-256 hashes before starting.

## How to read the paper's comparisons

| Question | Controlled comparison | Outcome |
| --- | --- | --- |
| Does adding ridge and recalibrating change the order? | Calibrate the last count alone (L) and the last count plus a weekly ridge forecast (P) separately, targeting 90% coverage. Keep group DRO fixed. | 28 of 252 orders changed. Risk fell in 14 and rose in 14. P minus L averaged −0.215 squared dollars, with a paired 95% interval of [−1.45, 0.86]. |
| Which step changed the order? | Change padding first (L to D), then add the current ridge forecast (D to P). | Of 28 final differences, 15 arose only at the padding step, 12 only at the forecast step and one at both. On eight other dates the changes canceled. The breakdown depends on the order of the steps. |
| Does shifting weight between market days help? | Keep P and worst-client scoring fixed. Compare a radius of 1/7 with uniform days. | 70 orders changed. Risk fell 32 times and rose 38. The mean rose from 614.69 to 615.31, a difference of +0.62 with a paired 95% interval of [−1.77, 3.12]. |
| Who benefits from group DRO? | Keep P and the day rule fixed and change the treatment of the three clients. | The mean weekly maximum fell from 755.36 to 615.31. The mean across clients rose from 413.91 to 424.74. Halving each average-rule order gave a weekly maximum of 682.45 on average. |
| Does covering more counts lower risk? | Compare the raw pair with the same pair after calibration. | Coverage rose from 10 to 226, but mean worst-client risk rose from 605.28 to 615.31. |
| When is the far endpoint enough? | Compare every range with its own endpoint farthest from zero. | 246 dates had short ranges. On the other six the ETH risks already dominated at zero for every allowed market stress. |

The reported score is the largest of the three clients' mean squared hourly dollar changes. Weeks receive equal weight. Decisions use the previous 168 hours. The main evaluation uses complete hours until the target count is released or the next scheduled Wednesday, whichever comes first. A 24-hour score is a sensitivity check. Results are retrospective, with hypothetical allocations and no trading costs.

## Find the evidence

* [Weekly ridge and order solver](study/analysis/study.py), [exact trade boundaries](study/analysis/boundaries.py), [independent signed-grid verification](study/analysis/verify.py) and [original extension design](study/analysis/design.md).
* [Matched calibration design](study/baseline_design.md), [solver](study/calibrated_last.py), [forecasts](study/baseline/forecasts.csv), [calibration history](study/baseline/history.csv) and [paired risk differences](study/baseline/paired.csv). The main rows have `design=one_eth`, `rho=1/7`, `period=all`, `from_rule=L`, `to_rule=P` and `window=risk`. The [weekly orders and scores](study/baseline/weekly.csv) include D, which uses P's padding around the last count.
* [Day weighting by week](study/data/weekly.csv) and [paired intervals](study/data/paired.csv). Select `design=one_eth` and `method=expanded` for the calibrated pair. For the full-period risk comparison, use `contrast=market`, `rho=1/7` and `vs_rho=0`.
* [Client comparison](study/account_compare.py), [design](study/account_design.md), [order-size control](study/hedge_controls.py), [per-week realized scores](study/controls/weeks.csv) and [aggregate scores](study/controls/summary.json). The control uses half the equal-client order in whole ticks, rounded toward zero. The fraction was selected after seeing the typical sizes.
* [Stress checks](study/check_stress.py), [counterexample intervals](study/generated/stress_overlap.json), [42 exact checks at the stress breakpoints](study/controls/knots.csv) and [endpoint verification](study/controls/verification.json).
* [Original proposal implementation, evaluation and preparation code](history/README.md). The original 50-week result uses a different training split and horizon. It is reported separately in the paper's reflection.

## What is reproduced

The replay starts from [the archived input panel](study/analysis/inputs/panels.json.gz). It refits the scaler and ridge using only previously public labels, recomputes intervals and solves the hedge. It runs each subsequent comparison against the original verified inputs to that stage and reconciles all 16 resulting CSVs with the saved reference values. The checks tolerate negligible floating-point differences across numerical libraries. Unchanged archived scripts also check the secondary fixed-BTC-value ETH and stock-index examples.

The crypto panel contains the five numerical inputs, release times, later counts and paired BTC/ETH price changes. For a replay date, the first 168 entries of each price array precede the decision. The following entries are for evaluation only. The [data guide](history/README.md) describes the source feeds and scope of the snapshots.

This repository contains the computation and its inputs. The report and editable LaTeX are supplied separately for the course.

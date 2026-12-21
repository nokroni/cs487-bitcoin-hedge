# Account objective comparison

Run cs487_account_objective_replay_20261214_01 reproduces a comparison first examined in the December 14 course review. The comparison is retrospective. This records the method and its checks before a new verification pass. The outcomes were already known. There is no fresh sample or tuning.

## Fixed inputs

Use the 252 eligible Bitcoin dates, archived calibrated range P and original price tape from cs487_calibrated_last_20261211_01. Use the two opposing positions of one ETH, the same signed BTC amount in each account, a 0.001 BTC grid without a size cap and ties resolved by smaller absolute order. Keep the weekly forecasts, last count, release times and calibration padding fixed. Use the original radius 1/7. Radius zero is a check. No alternative model or size is selected.

## Comparison

For the average rule, each account gets weight one third. Maximize that mean over the same possible counts and the same seven-day market distribution for all accounts. For group DRO, maximize the largest client risk over the identical uncertainty set. For both rules take the minimum over signed orders. Averaging individual worst scores obtained under different day weights would be a different benchmark.

Score both orders on the actual later count and the same complete hourly moves to the earlier of release or the next scheduled Wednesday. Do this separately for each client, then compute the maximum and the mean of the three scores per date. Average weeks equally. Repeat for the first 24 hours. The main change is group DRO minus the average rule. Use the original 10,000 paired resamples of 64 four-Wednesday calendar blocks, including the four gaps in the calendar, with seed 20261130. The exercise estimates variability on a reused sample. It does not establish future performance.

## Implementation and checks

The order calculation uses the original comparison script from the course review. It evaluates the signed grid directly, compares both endpoints and moves one day's weight to another at the primary radius. It also checks the mean-rule solution from the two adjacent ticks around its continuous minimizer. Searching through the maximum absolute exposure with two extra ticks includes every minimizer because both endpoint losses and the opposing-client envelope rise beyond the farthest endpoint.

The independent check uses convex first differences, both signs, all 42 extreme transfers of market weight at 1/7, second moments for realized risk and resampled calendar weights. It compares both methods at both radii and both horizons, and checks the published January 8 example against all client scores. The two primary result CSV files must match those from the course review byte for byte in the reference environment. Section and table numbering may change with typesetting.

This verification extends the explanation of the group objective. The paper's main mathematical claim concerns endpoint sufficiency, the rounded midpoint under equal opposing holdings and the next grid threshold. The average comparison and both January examples are applications.

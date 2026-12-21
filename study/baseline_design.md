# Matched calibration of the last published count

ID cs487_calibrated_last_20261211_01. Design fixed December 11, 2026 before computing this comparison. This is a retrospective extension suggested after the review of report v19. It reuses the CS487-MARKET-20261211-A observations. Neither the dates nor the lead risk metric constitute a fresh test.

## Comparison

Use all 252 eligible Bitcoin Wednesdays from 2022-01-05 to 2026-11-25. Include the 2021 warm-up in the score history only. Use exactly the 52 most recent forecast dates strictly before each issue whose target was public at or before that issue. Rank 48 (one-based) targets 90% coverage in each method. A forecast issued before a reporting delay stays ineligible for calibration until its actual release. Each current target is unpublished at issue.

* L uses the last published count plus and minus the rank-48 absolute error of earlier last counts. It uses no ridge inputs for padding, endpoints or orders.
* P is the existing pair of the last count and weekly ordinary ridge, extended at both ends by the rank-48 distance of the earlier targets from their respective forecast pairs. Reconstruct and check every archived P interval and order. The predictor, training protocol and set of calibration dates stay fixed.
* D is a diagnostic only. Use the last count as center with the pair's padding. L to D changes the padding, then D to P adds the ridge endpoint. This ordering is descriptive and has no independent calibration target. Use it to explain the sign of the policy contrast. Compare the outward change in maximum forecast magnitude with the drop in padding. No causal interpretation.

Primary contrast is P minus L in mean realized worst-account risk. Negative favors P. Prioritize the original one-ETH accounts and market radius 1/7. Hold the hedge method fixed, with count conversion 1/200,000 BTC, uncapped 0.001 BTC signed grid, smaller magnitude on ties, seven trailing 24-hour paired BTC/ETH blocks, and the same TV stress set. Score the true later count and complete hourly moves to release or the next scheduled Wednesday, whichever is earlier. Take a maximum of three account means per week. Average weeks equally. Reuse the archived optimizer. Validate with a separate signed search on both sides and explicit extreme day weights.

## Reporting

Report number covered, interval widths, switches, risk lower/equal/higher, mean paired differences, client outcomes and annual breakdowns. Compare weekly coverage indicators and widths using the same date pairs. Record cases newly covered and lost in each direction. Report the primary comparison for January 8 and 15, 2025. Sensitivities use all six archived radii, fixed BTC-value ETH holdings and first 24 hours. This does not extend the equity pilot with its shorter startup calibration. Do not select a best radius.

Use the earlier paired moving block procedure for the differences, retaining calendar gaps. Seed 20261130, 10,000 draws, four consecutive Wednesday slots per block sampled with replacement, 64 blocks per pooled draw. Keep only eligible rows when computing each replicate's mean. Use the 2.5 and 97.5 percentiles. These intervals are descriptive, with no adjustment for multiple comparisons. A similar sample coverage is not proof of equal population coverage. No independent market outcomes, new data collection or retuning.

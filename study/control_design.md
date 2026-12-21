# A fixed fraction of the average order and the role of each far endpoint

CS 487/687 · report v23 · retrospective verification of v22 review calculations

The mathematical claim is the condition for preserving scores on every one-sided range, with the additional midpoint and tick rules for equal opposing holdings. Here we verify two consequences on archived observations. These are checks of previously observed diagnostics. The comparisons do not use a new test set.

## Scope

Use all 252 archived Wednesdays, one ETH per opposing client, the same unbounded 0.001 BTC grid, one order per client and the original tie rule. Reuse both forecasts and all original choices for the calibrated pair P. Never refit a predictor, change the padding or choose a different stress level. Inputs and original review results are identified in [the freeze](controls/freeze.json).

## The size comparison on page 10

The equal-weight and group DRO orders were already known. Their average absolute sizes suggested testing one half as a simple, fixed multiplier. No search for a multiplier was performed. Divide the signed, already rounded equal-client order by two and round any half tick toward zero. For example, 37 ticks become 18 and −37 become −18. This is a transformation of an order. It does not solve another version of the risk minimization problem.

Use P at the primary radius 1/7. Keep all days, including those with zero trades. Use the later CFTC count and complete hourly changes until release or the next decision, whichever comes first. For each client take the mean squared change in dollars over those hours. Record the maximum and arithmetic mean over the three clients before averaging weeks equally. Keep the original average order, its half, group DRO and no trade as a reference. For January 8, 2025 also compute ex ante scores from the 168 earlier hours, choosing common day weights for the average and client-specific maximizing weights for the highest risk.

Pair differences as group DRO minus each comparator. Use 10,000 paired draws of 64 four-Wednesday blocks, seed 20261130, with the four calendar gaps preserved. Use 2.5% and 97.5% percentiles. Changes and intervals use unrounded differences. Describe the comparison as exploratory. Similar overall size does not imply matching trade dates or identify the causal effect of order size.

## The endpoint result on page 11

Compare the unpadded pair and P each with its own farthest endpoint. Check that the former lies in P, and that all seven pre-decision BTC blocks have positive energy. Verify the 3,024 records at the six archived radii. On dates with both exposures short, Proposition 1 applies at every radius. On remaining dates check the strict zero-order inequality for P at all seven knots k/7 by exact arithmetic on cents and archived decimal contract counts. At zero the ETH scores coincide. Both sides interpolate linearly. The strict inequality then covers all radii from 0 to 6/7, and all subranges of P select zero on those dates. This only establishes agreement of the selected order on the crossing dates.

## Checks

Reproduce the archived review scores, resampled differences and knot records. Independently calculate realized client scores from whole cents, reconstruct the January planning comparison using explicit day weight transfers, recompute block intervals from calendar sums, and compare the knot calculation with explicit enumeration of day weights. Exclude no dates and report discrepancies before publication.

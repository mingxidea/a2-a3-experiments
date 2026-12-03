# Kodak aggregate protocol

Active A3 source count 24, image count 960. FR v2 available no.

Aggregate ten styles within each source first, then give each source equal weight. SD is sample SD across sources. The percentile 95% CI uses 1000 source bootstrap draws, seed 20261203. The same draws are reused for each metric and point.

The conventional frontier considers settings present for every source with every stream strictly below 0.24 bpp. Budget slices require the chosen single fallback setting to meet the cap for every source. If no shared setting is feasible, the CSV marks that explicitly. Lower LPIPS and DISTS are preferred. The A3 curve retains all nominal operating points.

For selectivity, a target-style candidate is compared with the nine other same-source same-rate candidates on the same target style head. Strict wins and half-tie wins are recorded separately. Per-source monotonicity ranks measured rates and point scores. Constant-score source series enter the source mean as zero and their count is shown separately.

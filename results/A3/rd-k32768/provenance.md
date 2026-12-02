# A3 high-dimensional rate–quality comparison

New RD has 84/84 rendered records, of which 84/84 meet the strict measured rate cap. 
See verification.log for each missing source/style/tag and applicable score coverage.

- The Linux GPU, software versions and source hashes used for this run are recorded in
  runtime-evidence.json. Fit and render used the app environment and the fixed A2
  receiver with native CFG 4, 30 denoising steps and seed 42.
- Each content fit ran 80 updates. Checkpoints 40, 60 and 80 were measured using the
  complete installed frame. If the learned scale missed the target by more than 10%
  or exceeded the cap, the encoder searched nearby scales using the trained CDF.
  Selection minimizes fixed-noise velocity MSE among candidates within 10% of target.

- This run initializes 32,768 values by dequantizing the frozen A2 Q8 VUP from
  `full24_baseline/input/content/{source}.vup` on the cloud worker, corresponding to
  `experiments/kodak_style_routes/full24/input/content/{source}.vup` in the project layout.
  Per-fit training.json records the exact packet path and checksum, candidate checkpoints,
  measured rates and the velocity-loss selection. The rANS receiver validates A3R2
  against the independently stored expected reconstruction before rendering.
- `initial_rate_check.csv` reports initial-scale probes and A3R2 byte savings against A3R1.
  `packet_diagnostics.csv` reports selected fitted packets, including measured installed bytes,
  header/CDF/rANS components, nonzero coefficients, RMSE relative to the initial vector,
  and zero-error receiver checks. Both use packet-level data before image scoring.
- Reference is the corresponding Kodak photo. The target-style metrics apply to rendered styles.
- PTQ inputs come from results/A3/a3-points.csv. K=8192 RD inputs come from
  results/A3/phase2_rd_curve.csv. The original historical measurement files supply initial scores.
- The Track A inputs come from the delivered Kodak24 full report. Its three archived reference
  images match the A3 references pixel for pixel. Selection uses the listed
  codec settings and a strict per-image cap. Historical DISTS/LPIPS supplements require two matching hashes.
  Conventional codec rows have one image per source/setting and no target-style assignment.
- Stream size, SHA-256 and image dimensions are checked against the actual files. Rate uses
  complete installed stream bytes times eight divided by original pixel count.
- Summary means use eligible rows. Metric-specific sample counts, the mean rate over their
  exact samples, and expected cohort sizes
  are recorded. The plot connects complete cohorts only and shows partial cohorts with open markers.
- Spearman cells use average ranks for ties and pairwise finite scores. Cells remain blank
  with fewer than three pairs or zero rank variance. The combined matrix mixes render and
  original-reconstruction tasks, so the two task-specific matrices are also provided.
- Rate trends are calculated within each method/source/style across actual rates. Style differences
  are centered within matched RD source/tag blocks containing all four styles. The style
  effect reports the fraction of centered variation explained by the style means.
- The PTQ comparison is emitted after all 84 RD renders are present. For each source
  and each of Q2, T075 and Q3, it selects the under-cap RD setting whose measured mean
  rate across all four styles is closest to the PTQ rate, preferring the lower rate on
  ties. Every pair uses the same source and target style. Rate and metric deltas are
  RD minus PTQ. Residual budget differences remain visible in the per-pair rate
  columns and can affect the score deltas. No interpolation is used.
- Missing scores remain blank. Current-run scoring evidence is recorded separately from
  retained historical values. The offline check found no DreamSim checkpoint, so the
  optional metric is skipped.

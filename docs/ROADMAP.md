# Roadmap: advanced ranking features by job family

This roadmap plans the next features for the ads ranking pipeline, grouped by
the job families they speak to: ads ML, recommendation and ranking, ML
platform and serving, and experimentation. It is a planning document. Nothing
here is built until its own PR lands with tests, a bench script, a raw report
in `reports/`, and a DECISIONS.md entry.

## Ground rules

These come from DECISIONS.md and the README limitations, and every item below
inherits them:

- The marketplace is simulated (`adrank/world.py`). Numbers show the pipeline
  works and how its parts interact. They are not production results, and no
  item may claim production scale, distributed training at scale, or HPC
  cluster use that did not happen.
- Spark runs in local mode and DDP runs as 2 processes on one machine. Any
  cluster-shaped setup is labelled with exactly what ran where.
- Point-in-time correctness holds: features for day d use only days d-7 to
  d-1, and new models train on the same day split (train days 7-11, calibrate
  day 12, test day 13, A/B day 14) unless the item says why not.
- Calibrated probabilities matter because auction prices use pCTR directly.
  A feature that improves AUC and breaks calibration is not done.
- Each feature ships the same way the recent ones did: module in `adrank/`,
  tests in `tests/`, bench in `bench/` writing `reports/<name>.json`, a
  README results section with the limits stated, a DECISIONS.md entry, and a
  CI step running the bench.

Effort is in slices, where one slice is one PR-sized working session:
S = 1 slice, M = 2-3 slices, L = 4 or more. Priority is P0 (do next),
P1 (do after the P0 set), P2 (worth doing, no urgency).

## Where the project stands

One pipeline run (`reports/results.json`): 20,000 users, 2,000 ads, 588,000
impressions over 14 days, 3.3% CTR. Server GBDT AUC 0.806 against a
true-model ceiling of 0.838, Spark ML logistic regression 0.799, deep ranker
0.801. Simulated A/B: +72.2% CTR and +17.5% revenue per user for model ranking
over bid x historical CTR, SRM p = 0.67, CUPED removes 5% of click variance,
A/A clean. Since then the repo added always-valid sequential testing, drift
and calibration monitoring, streaming decayed features with batch parity, a
serving load test, and an ONNX int8 quantization study with a negative result
for tree models. The README "Next steps" list (two-tower retrieval, budget
pacing, exploration with IPW) is still open, and candidates are still handed
to the ranker rather than retrieved: 20 random ads per request in
`adrank/experiment.py` and `adrank/world.py`.

## Status of every candidate feature

| Feature | Job family | Status | Priority |
| --- | --- | --- | --- |
| Two-tower retrieval with ANN index | Recommendation / ranking | Done with exact search, ANN deferred | P0 |
| Exploration logging with IPW | Ads ML | Not started | P0 |
| Budget pacing | Ads ML | Done, simulated day replay, not wired into serving | P0 |
| Multi-objective ranking and diversity re-ranking | Recommendation / ranking | Not started | P0 |
| Model registry, shadow and canary deployment | ML platform / serving | Done, local-filesystem registry wired into /rank | P0 |
| Heterogeneous treatment effects | Experimentation | Not started | P1 |
| Online feature store consistency checks | ML platform / serving | Partial: parity tests exist, no skew monitor | P1 |
| Streaming feature updates | ML platform / serving | Done, not wired into serving | P1 to finish |
| Spark cluster-mode compose setup | ML platform / serving | Not started | P2 |
| Drift and calibration monitoring | ML platform / serving | Done | P2 to extend |
| Sequential A/B testing | Experimentation | Done | P2 to extend |
| ONNX quantization | ML platform / serving | Done, negative result for trees | P2 to extend |
| Load testing the rank endpoint | ML platform / serving | Done, single process | P2 to extend |

## Top 5, in implementation order

1. **Two-tower retrieval with ANN index** ([#7](https://github.com/HridaySainathuni/ads-ranking-pipeline/issues/7)).
   Candidate generation is the largest missing stage. Today the ranker scores
   20 random ads, so the system cannot answer the first question a ranking
   interview asks: how do you get from full inventory to a few hundred
   candidates? It also reuses the content-view signal that already does most
   of the personalization work.
2. **Exploration logging with inverse propensity weighting** ([#8](https://github.com/HridaySainathuni/ads-ranking-pipeline/issues/8)).
   The logging policy ranks by bid with noise and records no propensity, so
   training data carries uncorrected selection bias. This is core ads ML and
   experimentation material, and the known true click model lets the
   estimators be graded against ground truth instead of asserted.
3. **Budget pacing** ([#9](https://github.com/HridaySainathuni/ads-ranking-pipeline/issues/9)).
   The most ads-specific item on the list and the one a generic recommender
   project cannot show. The auction and second-price pricing already exist,
   so pacing is a controller plus a simulated day, not a new system.
4. **Multi-objective ranking and diversity re-ranking** ([#10](https://github.com/HridaySainathuni/ads-ranking-pipeline/issues/10)).
   Single-objective eCPM is the textbook starting point. A conversion value
   model plus slate diversity shows tradeoff thinking, and the simulated
   world can measure the Pareto frontier instead of picking weights by taste.
   It comes after pacing because both change what wins the auction, and
   pacing is the smaller, more contained change.
5. **Model registry with shadow scoring and canary rollout** ([#11](https://github.com/HridaySainathuni/ads-ranking-pipeline/issues/11)).
   Deployment is currently a file path in `adrank/serving.py`. This closes
   the ML platform story that drift monitoring, the load test, and ONNX
   parity started, and it gives the other four items a safe way to ship.

Heterogeneous treatment effects is the first item after the top 5. It is
high-value experimentation work, but the experimentation family already has
sequential testing, CUPED, SRM, and A/A in the repo, while retrieval,
pacing, and deployment are whole stages with nothing in them yet.

## Ads ML

### Exploration logging with inverse propensity weighting

- **Status:** Not started. P0, effort M. Issue #8.
- **What it proves:** Training on logged bandit feedback without correcting
  for the logging policy, and evaluating a new policy off-policy before
  running it. This is the standard ads ML interview topic this repo cannot
  currently discuss from its own code.
- **Implementation sketch:** `adrank/world.py` `log_impressions` ranks 20
  random candidates by bid x lognormal noise and keeps the top 3, recording
  no propensity. Add an exploration logging policy (softmax over eCPM with a
  stated temperature, or epsilon-greedy over the auction order) that records
  the exact propensity of each shown ad in each slot, including the position
  effect. New `adrank/ope.py` implements IPS, clipped IPS, self-normalized
  IPS, and a doubly robust estimator using the GBDT as the reward model, each
  reporting effective sample size. Train a GBDT variant with IPW sample
  weights in `adrank/models.py` `train_gbdt` and compare.
- **Tests and bench:** Tests that propensities match the policy definition on
  hand-computed cases, weights are clipped at the stated bound, and the
  estimators recover a known value on synthetic data with known propensities.
  `bench/exploration_ipw.py` runs repeated seeds and writes
  `reports/exploration_ipw.json`: bias and variance of naive, IPS, clipped
  IPS, SNIPS, and DR estimates of a target policy's CTR and revenue against
  the ground truth from `true_ctr`, plus offline AUC and calibration with and
  without IPW training weights, plus the CTR and revenue the exploration
  policy itself gives up while exploring.
- **README number:** An estimator bias and variance table graded against
  ground truth, the exploration cost, and the IPW-trained model's offline
  delta. The honest limit: propensities are exact because the policy is ours,
  which real logs rarely guarantee.
- **Effort / priority:** M, P0.

### Budget pacing

- **Status:** Done Dec 26, 2026 in `adrank/pacing.py` with `bench/budget_pacing.py` and `reports/budget_pacing.json`: multiplicative bid shading in [0.02, 1.0] against a traffic-weighted target curve, hard stop at budget, gain 2 and gain 6 measured against unpaced. Not wired into `/rank`. Issue #9.
- **What it proves:** Advertiser-side mechanics: daily budgets, spend
  smoothing over the day, and the interaction between pacing multipliers and
  second-price auction pricing. Distinctly ads, not generic ranking.
- **Implementation sketch:** `adrank/world.py` gives each ad a fixed max CPC
  bid and no budget, so a high bidder wins all day. Add per-advertiser daily
  budgets sized so a stated share bind, an hour-of-day request curve to pace
  against (the world already has `hour_effect` for click propensity), and
  `adrank/pacing.py`: a controller (multiplicative update or PID) that shades
  each advertiser's effective bid by a multiplier driven by spend so far
  versus the target spend curve, with a hard stop at budget. `run_auction`
  in `adrank/auction.py` keeps GSP pricing; pacing changes the bid that
  enters, and the DECISIONS entry must state what the winner pays relative to
  the shaded and unshaded bid.
- **Tests and bench:** Tests that spend never exceeds budget, the multiplier
  falls when ahead of target and rises when behind, an exhausted advertiser
  wins nothing, and unpaced auction results are unchanged. `bench/budget_pacing.py`
  writes `reports/budget_pacing.json`: spend-by-hour curves paced versus
  unpaced, budget exhaustion time, clicks and revenue per dollar, and share
  of spend in peak hours, for at least two controller settings.
- **README number:** Exhaustion time and revenue per dollar, paced versus
  unpaced, with the simulated budget distribution stated as an assumption.
- **Effort / priority:** M, P0.

### Drift and calibration monitoring (cross-listed under ML platform)

Done in `adrank/drift.py`. It sits under ML platform below, but the ads ML
reading is the calibration half: overall predicted over observed clicks
alerts at 1.48 on the simulated drifted day while iOS stays at 0.98, so the
fix is segment-specific, and miscalibration misprices the auction even when
ranking is unchanged.

## Recommendation and ranking

### Two-tower retrieval with ANN index

- **Status:** Done Dec 25, 2026 with exact brute-force search labelled exact, recall@100 0.255 vs true-CTR oracle in `reports/retrieval.json`. ANN index deferred until inventory size makes exact search bind. Issue #7.
- **What it proves:** The retrieval stage of a two-stage ranking system:
  embedding-based candidate generation, approximate nearest neighbor search
  with a measured recall and latency tradeoff, and retrieve-then-rank
  evaluation end to end. This is the centerpiece of recommendation and
  ranking interviews at companies like Snap, Roblox, Meta, and TikTok.
- **Implementation sketch:** New `adrank/retrieval.py`. User tower inputs:
  the 16-category content-view share vector (the densest interest signal in
  this world, per DECISIONS.md), user CTR and log-impressions aggregates.
  Ad tower inputs: category and advertiser embeddings, log bid, ad CTR and
  log-impressions aggregates. Train with in-batch negatives on days 7-11
  impressions, with the sampled-softmax correction stated or its absence
  called out. Export ad embeddings for all 2,000 ads, serve exact brute-force
  inner-product search as the reference, and add an ANN index (IVF with
  measured nprobe, or HNSW via a pinned dependency) whose recall is graded
  against brute force. Retrieved top-K feeds the existing GBDT and auction in
  the `adrank/experiment.py` harness, replacing random candidates. The
  inventory is 2,000 ads, so the ANN index is there to measure the tradeoff,
  not because brute force is too slow, and the README must say so.
- **Tests and bench:** Tests for embedding shape and normalization, ANN
  recall@K against brute force on a fixed seed, and cold user and cold ad
  fallback to priors. `bench/retrieval.py` writes `reports/retrieval.json`:
  recall@20/100/200 against brute force and against the true-CTR oracle
  top-K, end-to-end clicks and revenue for retrieve-then-rank versus the
  current random-20 candidates, index build time, query p50 and p99, and
  index size.
- **README number:** Recall@100 and the click and revenue delta over random
  candidates, with the 2,000-ad inventory limit stated next to it.
- **Effort / priority:** L, P0.

### Multi-objective ranking and diversity re-ranking

- **Status:** Not started. P0, effort M. Issue #10.
- **What it proves:** Ranking past a single objective: combining click,
  conversion value, and revenue with explicit tradeoff weights, and treating
  the 3-slot slate as a set (diversity across advertisers and categories)
  instead of three independent picks.
- **Implementation sketch:** `adrank/auction.py` ranks by eCPM = bid x pCTR
  only. Add a conversion model to `adrank/world.py` with known ground truth
  (probability of conversion given click, depending on stated factors such as
  category fit and ad quality), train a pCVR model the same way as pCTR, and
  add `adrank/rerank.py`: a combined score with explicit weights (for
  example bid x pCTR x (1 + w x pCVR x value)) and an MMR-style diversity
  penalty on same advertiser or category within the slate. Weight 0 and
  penalty 0 must reproduce today's eCPM order exactly. Pricing under the
  combined score needs a stated rule, since GSP assumes ranking by eCPM.
- **Tests and bench:** Hand-computed ordering tests, the zero-weight
  equivalence test, and a test that maximal diversity penalty produces
  distinct advertisers when alternatives exist. `bench/multi_objective.py`
  writes `reports/multi_objective.json`: a sweep of tradeoff weight and
  diversity penalty in the simulated A/B harness reporting clicks,
  conversions, revenue, and distinct advertisers and categories per slate.
- **README number:** Conversions and revenue gained and clicks given up at a
  chosen operating point on the measured Pareto frontier, with the simulated
  conversion model named as an assumption.
- **Effort / priority:** M, P0.

## ML platform and serving

### Model registry, shadow and canary deployment

- **Status:** Done Dec 31, 2026. Shadow/canary controller in
  `adrank/deployment.py` (PR #16), then the registry wiring: immutable
  versioned artifacts with lineage and checksums in `adrank/registry.py`,
  champion/candidate pointers with deployment state persisted, serving
  loads the champion pointer and routes shadow/canary through `/rank`
  (control arm never canaried), rollback persisted across restarts,
  promotion on reload. Bench `bench/model_registry.py` writes
  `reports/model_registry.json`. Local-filesystem registry only, not
  hosted. Issue #11.
- **What it proves:** The deployment lifecycle around a model: versioned
  artifacts with lineage, shadow evaluation on live-shaped traffic without
  user impact, canary rollout on a hashed user share, and rollback driven by
  the drift and calibration monitors that already exist.
- **Implementation sketch:** Today `adrank/serving.py` loads
  `artifacts/server_model.onnx` by path, with no version. New
  `adrank/registry.py`: register, list, and promote versions on the local
  filesystem, each with metadata (git SHA, training data window, AUC,
  normalized entropy, calibration ratio, ONNX parity diff, calibration curve
  arrays). Serving loads the promoted version. Shadow mode scores each
  `/rank` request with a candidate model, returns champion placements
  unchanged, and logs disagreement. Canary mode routes a stated share of
  users to the candidate using `adrank/assignment.py` hashing, with the
  interaction with the existing A/B arms documented, and rolls back when
  `adrank/drift.py` calibration or drift thresholds alert.
- **Tests and bench:** Registry round-trip and promotion tests, a test that
  shadow mode returns identical placements, canary share matching the hash
  assignment, and a rollback test driven by a deliberately miscalibrated
  candidate. `bench/shadow_canary.py` writes `reports/shadow_canary.json`:
  shadow disagreement (mean and max pCTR difference, placement overlap),
  canary detection time for injected miscalibration, and added p50 and p99
  latency from shadow scoring.
- **README number:** Shadow disagreement, rollback detection result, and
  latency cost, labelled as a local-filesystem registry, not a hosted one.
- **Effort / priority:** M, P0.

### Online feature store consistency checks

- **Status:** Partial. P1, effort S to M. No issue yet.
- **What it proves:** Training-serving skew detection, the failure mode that
  silently invalidates offline metrics. The repo has the parity half; it
  lacks the monitor half.
- **Implementation sketch:** What exists: `adrank/feature_store.py` has two
  lookup paths (batch `feature_frame`, per-request `online_features`) held
  identical by `tests/test_feature_store.py`, prior fallback for unknown
  entities, and `adrank/streaming.py` proves streaming versus batch parity to
  4.7e-16. What is missing: a checker that samples served requests, logs the
  exact feature vector used at serving time, recomputes the same features
  offline from the raw logs as of that timestamp, and reports per-feature
  skew rate and magnitude with alert thresholds, plus a freshness check on
  how old each aggregate is (the streaming bench already measures staleness).
  Add `adrank/skew.py` and wire feature logging into `Ranker.score` behind a
  flag so the latency cost is measured, not assumed.
- **Tests and bench:** Tests that identical paths report zero skew and an
  injected skew (stale snapshot, wrong prior, off-by-one day window) is
  detected and attributed to the right feature. `bench/feature_skew.py`
  writes `reports/feature_skew.json`: skew rate and magnitude per feature for
  the clean path and each injected fault, detection latency in requests, and
  the p50 and p99 cost of feature logging on `/rank`.
- **README number:** Injected faults detected, clean-path skew of zero, and
  logging latency cost.
- **Effort / priority:** S to M, P1. Small, and it hardens every other item.

### Streaming feature updates

- **Status:** Done in `adrank/streaming.py`, not wired into serving. P1 to
  finish, effort M. No issue yet.
- **What it proves:** Incremental online aggregates with exponential decay,
  exact parity against batch point-in-time recomputation, and a measured
  staleness improvement over a daily snapshot. Already proven: 3.25
  microseconds p50 per update, 252,088 events per second in one Python
  process, max CTR parity error 4.7e-16 over 169,659 entities, and roughly
  24 hours of median staleness removed for ads and advertisers
  (`reports/streaming_features.json`).
- **Implementation sketch for the remaining work:** Two gaps are stated in
  the README. First, decayed features are a different definition from the
  7-day windowed features the served GBDT trains on, so adoption means
  generating decayed point-in-time training features and retraining, then
  comparing offline metrics and A/B lift against the windowed model. Second,
  click labels arrive with the impression in the simulation; a delayed-label
  join with a stated policy for unlabeled impressions is needed before the
  numbers mean anything for a real stream. Then wire `StreamingFeatures`
  into `adrank/serving.py` behind the same interface as `FeatureStore`.
- **Tests and bench:** Existing tests cover decay math, late-event order
  independence, and parity. New tests for delayed labels (an impression
  updates counts now and clicks when the label lands, exactly once) and
  serving parity between the streaming store and a batch recomputation.
  Extend `bench/streaming_features.py` to report retrained-model AUC and
  calibration on decayed features versus windowed features, and staleness
  under label delay.
- **README number:** Already published above. The finishing number is the
  retrained model's offline delta on decayed features, which decides whether
  streaming is adopted or stays machinery.
- **Effort / priority:** M, P1.

### Drift and calibration monitoring

- **Status:** Done in `adrank/drift.py`. P2 to extend, effort S. No issue yet.
- **What it proves:** Post-launch model health: PSI and KS feature drift and
  calibration ratio and ECE overall and by segment, with warn and alert
  thresholds whose false-alarm behavior is measured on stable days. Already
  proven: the drifted day alerts on user_ctr_7d (PSI 0.592), log_bid (0.545),
  and is_android (0.207), overall calibration alerts at 1.48 with Android at
  1.78 and iOS ok at 0.98, and 6 stable days produce no alerts
  (`reports/drift_monitoring.json`).
- **Implementation sketch for the remaining work:** The monitor writes a JSON
  report and stops. Extensions, in order: alert routing with a stated
  owner and runbook per alert type; a retraining or recalibration trigger
  that consumes the report (recalibrate the isotonic curve on recent days
  when calibration alerts but feature drift does not, retrain when both
  alert); and prediction-distribution drift on pCTR itself, which needs no
  labels and fires before calibration can be measured. The trigger work
  depends on the model registry item for a safe way to ship the fix.
- **Tests and bench:** Existing tests cover exact PSI, KS, and ECE values and
  drift detection. New tests that each alert type maps to its action and that
  recalibration on a drifted window restores the calibration ratio toward
  1.0 on the next day. Extend `bench/drift_monitoring.py` to report days to
  detection and calibration ratio before and after the triggered fix.
- **README number:** Already published above. The extension number is
  detection time and post-fix calibration.
- **Effort / priority:** S, P2, after the registry.

### ONNX quantization

- **Status:** Done in `adrank/quantization.py`, negative result. P2 to extend,
  effort S. No issue yet.
- **What it proves:** Knowing when a standard optimization does not apply.
  Dynamic int8 quantization needs MatMul or Gemm weights; the tree exports
  are a single TreeEnsemble node, so `quantize_dynamic` fails on both
  graphs. An int8 grid over thresholds and leaf weights keeps AUC parity
  (server 0.737248 to 0.737374 on the bench table) but saves no size or
  latency as a dequantized fp32 graph, and individual probabilities move up
  to 0.11, which matters for auction pricing. Dropping the unused
  nodes_hitrates attribute is a free 13% at exactly zero prediction change
  (`reports/onnx_quantization.json`).
- **Implementation sketch for the remaining work:** Two follow-ups, both
  small. Apply hitrates removal to the shipped export, gated on the serving
  parity check in `adrank/onnx_export.py`, and republish size and latency.
  And if the deep ranker is ever served, run dynamic int8 on its MatMul
  layers, where the technique actually applies, measuring size, latency, and
  AUC and calibration parity. Quantizing the trees further is explicitly not
  planned; DECISIONS.md records why.
- **Tests and bench:** Existing tests cover the dynamic-quantization failure,
  int8 grid parity, and exact zero diff for hitrates removal. New test that
  the shipped export has no hitrates and matches scikit-learn within the
  existing parity bound. Extend `bench/onnx_quantization.py` only if the deep
  ranker is quantized.
- **README number:** Already published above. The follow-up number is the
  shipped server model at 13% smaller with zero prediction change.
- **Effort / priority:** S, P2.

### Load testing the rank endpoint

- **Status:** Done in `bench/load_serving.py`, single process. P2 to extend,
  effort S to M. No issue yet.
- **What it proves:** Serving capacity behavior under concurrency, and honest
  bottleneck attribution. Already proven: throughput is flat around 233-311
  requests per second from 1 to 64 clients while p99 grows from 3.44 ms to
  323.58 ms, because one Python process queues behind the GIL
  (`reports/load_serving.json`). These are in-process, simulated-marketplace
  numbers, not production traffic.
- **Implementation sketch for the remaining work:** The README conclusion is
  that the fix is multiple worker processes behind a load balancer. Prove it:
  run the service under uvicorn with 1, 2, and 4 workers (and state the
  machine's core count), repeat the concurrency sweep, and report throughput
  and p50 and p99 per worker count. Also add a candidate-count sweep (20,
  100, 500 candidates, the `RankRequest` maximum) since retrieval will hand
  the ranker more candidates than today's 20, and a soak run long enough to
  show memory behavior of the in-memory feature store.
- **Tests and bench:** Existing tests cover percentile and summary math. The
  bench itself is the deliverable: extend `bench/load_serving.py` to write
  per-worker-count and per-candidate-count tables to
  `reports/load_serving.json`, with the hardware stated in the report.
- **README number:** Already published above. The extension number is
  throughput and p99 scaling with worker count, next to the core count it
  ran on.
- **Effort / priority:** S to M, P2. Rises to P1 once retrieval lands,
  because candidate count becomes a serving cost.

### Spark cluster-mode compose setup

- **Status:** Not started. P2, effort M. No issue yet.
- **What it proves:** That the feature pipeline code runs against a Spark
  cluster manager, not only local mode: executor memory, shuffle partitions,
  and stage behavior when data moves between processes. It does not prove
  production scale, and must not be described as if it does.
- **Implementation sketch:** `adrank/features.py` `spark_session` builds a
  local session today, and the README states Spark runs in local mode. Add a
  `docker-compose.yml` with one Spark master and two workers on a single
  host, a session builder that takes the master URL from the environment,
  and a script that runs `build_features` and `latest_feature_store` against
  the compose cluster and diffs the output against the local-mode run on the
  same input. Label it everywhere as single-host containers: it exercises
  cluster-mode code paths, scheduling, and shuffle, at simulated data size.
  CI has no Docker guarantee, so the compose run is a documented manual step
  with its report committed, while CI keeps the local-mode pipeline run.
- **Tests and bench:** The parity diff is the test: identical feature tables
  from local and cluster mode, checked by a script whose output lands in
  `reports/spark_cluster.json` with executor count, partition counts, stage
  times, and the host description. Unit tests keep covering feature logic in
  local mode.
- **README number:** Local versus cluster-mode runtime and exact output
  parity, with "single host, two worker containers, simulated data" in the
  same sentence as any speedup.
- **Effort / priority:** M, P2. Lowest priority on the list: it changes no
  model or product behavior, and the honest label limits what it can claim.
  It is worth doing only after the top 5.

## Experimentation

### Sequential A/B testing

- **Status:** Done in `adrank/sequential.py`. P2 to extend, effort S. No
  issue yet.
- **What it proves:** Always-valid inference under peeking. Already proven:
  naive peeking every 1,000 users per arm to 50,000 runs a 32.7%
  false-positive rate, the mSPRT always-valid rule runs 1.9% with 76.8%
  power at a +10% relative CTR effect, the 95% confidence sequence covers at
  every look in 98.1% of runs at 1.56x fixed-horizon width, and median
  stopping is 26,000 users per arm among rejecting runs
  (`reports/sequential_peeking.json`). The variance is plug-in, so the
  guarantee is the normal approximation, stated in the README.
- **Implementation sketch for the remaining work:** Two extensions. Combine
  CUPED with sequential testing (variance reduction inside the always-valid
  statistic, checking the false-positive rate stays controlled when the
  covariate adjustment is estimated from accumulating data). And add a
  group-sequential alpha-spending option (O'Brien-Fleming) for teams that
  can fix the look schedule, with a head-to-head on power and expected sample
  size against mSPRT, since DECISIONS.md chose mSPRT over alpha spending on
  flexibility grounds and the cost of that choice should be measured.
- **Tests and bench:** Existing tests cover the p-value and confidence
  sequence math and simulated peeking. New tests that CUPED-sequential keeps
  the false-positive rate at or below nominal under peeking. Extend
  `bench/sequential_peeking.py` to report CUPED-sequential and
  alpha-spending rows next to the current table.
- **README number:** Already published above. The extension number is power
  and expected sample size for CUPED-sequential and alpha spending against
  the current mSPRT row.
- **Effort / priority:** S, P2.

### Heterogeneous treatment effects

- **Status:** Not started. P1, effort M. No issue yet; first item after the
  top 5.
- **What it proves:** Reading an experiment past the average effect: which
  users the new ranker helps or hurts, whether a segment should get a
  different policy, and how to estimate that without fooling yourself with
  subgroup fishing. The simulated world is unusually good for this, because
  each user's true effect can be computed from `true_ctr` under both
  policies and the estimator can be graded against it.
- **Implementation sketch:** `adrank/experiment.py` `analyze` reports
  average lift per user with SRM, CUPED, and A/A. Add `adrank/hte.py`:
  pre-registered subgroup lifts (device, category-interest strength, user
  activity, pre-period views) with interaction tests and a multiple
  comparison correction; a T-learner and an R-learner or DR-learner using the
  existing GBDT machinery over user features; and a policy-value estimate for
  treating only users with predicted positive effect. Cross-fitting so the
  same users do not train and grade the effect model.
- **Tests and bench:** Tests that subgroup lifts recover a planted
  interaction in synthetic data, the correction controls false positives
  across subgroups under a null, and cross-fitting keeps estimates honest
  under a pure-noise effect. `bench/hte.py` writes `reports/hte.json`:
  estimated versus true per-user effects (correlation and calibration of
  predicted effect buckets), subgroup table with corrected intervals, and
  the value of the treat-if-positive policy against treat-all and
  treat-none, all graded against ground truth.
- **README number:** Effect-estimate accuracy against the known true effects
  and the policy value of segment-targeted rollout, with the simulated-world
  limit stated.
- **Effort / priority:** M, P1.

### Exploration logging with IPW (cross-listed under Ads ML)

Planned under Ads ML above (issue #8). The experimentation reading is
off-policy evaluation: estimating a new ranker's CTR and revenue from logged
data with IPS and doubly robust estimators before spending users on an A/B
test, graded here against ground truth.

## What is not on this roadmap

- Production scale claims of any kind. The inventory is 2,000 ads and the
  traffic is simulated; items above measure mechanisms and tradeoffs.
- Serving the deep ranker. It ties the GBDT at 0.801 versus 0.806 AUC and
  costs more to serve; DECISIONS.md keeps trees in production until there is
  enough data per user for embeddings to pay off. Retrieval reuses embedding
  machinery where it has a clearer job.
- A hosted feature store, registry, or experiment platform. Local,
  inspectable versions that prove the concepts come first.
- Real datasets. The simulated world is what makes ground-truth grading of
  estimators, retrieval recall, and treatment effects possible.

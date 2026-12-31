# Ads Ranking Pipeline

An end-to-end ads ranking system: Spark feature pipelines, click-through rate models, a deep ranking model trained with PyTorch DistributedDataParallel, an auction, an ONNX serving layer, a smaller model for on-device ranking, and a simulated A/B test that measures what the new ranker actually changes.

Public click logs can't answer the question that matters most for a ranking model: if we rank with it, do people click more and does revenue go up? This project builds a synthetic ad marketplace with a known click model, so every step from features to the A/B readout can be checked against the truth.

## Results

All numbers come from one run of `python scripts/run_pipeline.py`: 20,000 users, 2,000 ads, and 588,000 logged impressions over 14 days, with a 3.3% click-through rate. Full output is in [reports/results.json](reports/results.json).

### Offline, on a held-out day

| Model | AUC | Normalized entropy | Calibration |
| --- | --- | --- | --- |
| Historical ad CTR | 0.618 | 0.980 | 1.01 |
| Spark ML logistic regression | 0.799 | 0.861 | 1.01 |
| Gradient-boosted trees, server | **0.806** | **0.847** | 1.02 |
| Gradient-boosted trees, mobile | 0.801 | 0.853 | 1.01 |
| Deep ranker, PyTorch DDP | 0.801 | 0.852 | 1.05 |
| True click probability (ceiling) | 0.838 | 0.801 | 1.02 |

Normalized entropy is log loss divided by the log loss of always predicting the average CTR. Lower is better, and below 1.0 means the model beats the base rate. Calibration is predicted clicks over actual clicks.

The deep ranker matches the tree model but does not beat it here. Most of its extra capacity goes to per-user and per-ad embeddings, and with about 15 impressions per user per week there is not enough data to learn them well. It also overfits after one pass over the data, which is common for click models with ID embeddings, so it trains for one epoch.

### Online, simulated A/B test

Control ranks ads by bid times the ad's historical CTR. Treatment ranks by bid times the server model's predicted CTR. Users are split by hashing their id, and each arm serves about 30,000 requests.

| Metric, per user | Control | Treatment | Lift | 95% CI |
| --- | --- | --- | --- | --- |
| Click-through rate | 4.99% | 8.59% | +72.2% | +65.7% to +78.7% |
| Clicks | 0.473 | 0.815 | +72.3% | +65.3% to +79.3% |
| Revenue | $0.613 | $0.721 | +17.5% | +12.3% to +22.8% |

- Sample ratio check: 9,523 vs 9,464 users, p = 0.67, so the split is healthy.
- CUPED on pre-period content views removes 5% of the variance in clicks per user.
- An A/A test with both arms on the control policy finds no significant difference on any metric (all p > 0.05).
- Revenue grows less than clicks because better-targeted ads win with smaller eCPM margins, which lowers second prices.

### Sequential testing: peeking without false positives

The A/B readout above is a fixed-horizon analysis: valid only if read once, at the planned sample size. Dashboards get checked daily, and stopping as soon as a naive p-value crosses 0.05 breaks the 5% false-positive rate. `adrank/sequential.py` implements always-valid inference (mixture sequential probability ratio test), which can be read after every batch and stopped at any look. `python bench/sequential_peeking.py` simulates 4,000 tests of Bernoulli users at 5% control CTR, peeked every 1,000 users per arm up to 50,000 per arm, stopping at the first p <= 0.05 ([reports/sequential_peeking.json](reports/sequential_peeking.json)):

| Simulated truth | Naive, peek every batch | Naive, final look only | Always-valid, peek every batch |
| --- | --- | --- | --- |
| No effect (false-positive rate) | 32.7% | 5.6% | **1.9%** |
| +10% relative CTR (power) | 97.1% | 94.3% | 76.8% |

- Peeking more often makes the naive rate worse: 20.2% at 10 looks, 32.7% at 50, 42.1% at 200, all to the same 50,000 per arm. The always-valid rate stays at or below 2.3% at every frequency.
- The 95% confidence sequence contains the true effect at every look at once in 98.1% of runs. It is 1.56x as wide as the fixed-horizon interval at the same sample size. That width, and the lower power, is the price of being allowed to peek and stop early: under the +10% effect the always-valid rule stops at a median of 26,000 users per arm among runs that reject, instead of always running to 50,000.
- Tau, the prior scale of the effect, is set to 0.5 percentage points before looking at data, the smallest lift worth detecting here. Halving or doubling it keeps the false-positive rate under 5% and moves power between 72.4% and 76.8%, so tau tunes power, not validity.
- These are simulated Bernoulli users with a plug-in variance, so the guarantee is the normal approximation, not an exact finite-sample bound.

### Drift and calibration monitoring

A model can get worse with no code change: the traffic mix shifts, or users stop clicking the way they used to. `adrank/drift.py` compares each day with a reference window on feature drift (population stability index and the Kolmogorov-Smirnov statistic per feature) and calibration drift (predicted over observed clicks, and expected calibration error, overall and by device and slot). `python bench/drift_monitoring.py` simulates a 7-day reference window and 7 monitored days of 20,000 impressions each, with day 11 drifted: the Android share rises from 50% to 72%, bids and the user historical-CTR feature shift up, and Android users click less than the model expects while iOS stays calibrated ([reports/drift_monitoring.json](reports/drift_monitoring.json)):

| Feature, drifted day | PSI | KS | Status |
| --- | --- | --- | --- |
| user_ctr_7d | 0.592 | 0.315 | alert |
| log_bid | 0.545 | 0.297 | alert |
| is_android | 0.207 | 0.220 | alert |
| slot | 0.034 | 0.081 | warn |
| ad_ctr_7d (control, did not move) | 0.0001 | 0.003 | ok |

| Calibration, drifted day | Predicted / observed | ECE | Status |
| --- | --- | --- | --- |
| Overall | 1.48 | 0.0168 | alert |
| Android | 1.78 | 0.0237 | alert |
| iOS | 0.98 | 0.0032 | ok |

- The 6 stable days produce no alerts. Their largest feature PSI is 0.0012 and largest KS is 0.012, far under the warn cutoffs of 0.10 and 0.05. One stable day warns on the slot 1 calibration segment (ratio 0.86), which is segment noise at a few hundred clicks per segment. That is why warn logs and only alert pages.
- The segment cut localizes the problem. Overall calibration alerts at 1.48, but iOS is fine at 0.98, so the fix belongs to Android, not to a global recalibration that would break iOS pricing.
- Thresholds are heuristics, not significance tests: PSI warn at 0.10 and alert at 0.25 (the usual scorecard rules of thumb), KS warn at 0.05 and alert at 0.10, calibration ratio warn outside 0.90 to 1.10 and alert outside 0.80 to 1.25, ECE warn at 0.01 and alert at 0.02. They are tuned for days with tens of thousands of impressions. All of this data is simulated.

### Streaming feature updates with decay

The Spark pipeline rebuilds 7-day aggregates once a day, so serving features are up to a day stale and an event counts fully until it falls out of the window. `adrank/streaming.py` updates the same four aggregates (user, ad, advertiser, user x category) one impression at a time, with exponential decay at a 48-hour half-life and the same prior smoothing as the batch pipeline. State per entity is three numbers, decayed impressions, decayed clicks, and the anchor timestamp, and a late event folds in exactly because decay is linear, so arrival order cannot change the result. `python bench/streaming_features.py` feeds a simulated 7-day stream of 200,000 impressions (20,000 users, 2,000 ads, 4.91% CTR) through it ([reports/streaming_features.json](reports/streaming_features.json)):

| Check | Result |
| --- | --- |
| Update latency per event, p50 / p95 / p99 | 3.25 µs / 3.93 µs / 5.29 µs |
| Update throughput, one Python process | 252,088 events/s |
| Parity vs batch point-in-time recomputation, day boundaries 1 to 6 and final | max CTR error 4.7e-16 over 169,659 entities |
| Max log-impressions parity error, final | 5.3e-15 |

Latency is chunk timing, 1,000 updates per chunk divided by chunk size, so p99 is a chunk average rather than a single-update tail. Parity compares against a from-scratch recomputation of the same decayed definition using only events before the query time. It is not parity with the Spark 7-day uniform window: decay changes the feature definition, so adopting these features means retraining on decayed point-in-time features, not swapping them under the current model.

Staleness at the end of day 7, age of the newest event in each entity's feature, streaming against a daily batch snapshot taken at the start of day 7, the freshest a once-a-day pipeline can be at that moment:

| Aggregate | Streaming p50 / p95 | Daily batch p50 / p95 | Entities missing from batch snapshot |
| --- | --- | --- | --- |
| user | 11.5 h / 49.8 h | 35.7 h / 73.8 h | 3 |
| ad | 1.8 h / 10.2 h | 25.8 h / 34.5 h | 0 |
| advertiser | 0.13 h / 0.73 h | 24.1 h / 24.8 h | 0 |
| user_cat | 70.6 h / 156.5 h | 86.1 h / 158.6 h | 15,919 |

- Streaming removes the snapshot lag, roughly 24 hours at the median for ads and advertisers, and covers entities first seen since the snapshot. 15,919 user x category pairs appear during day 7 and have no batch feature at all; streaming has them from their first impression.
- Streaming does not fix sparsity. The median user x category feature is still 70.6 hours old because most pairs are rarely seen, and 81% are over a day old. Decay plus prior smoothing is what keeps those values sane, not freshness.
- Click labels arrive with the impression in this simulation. Real click labels lag, so a production version needs a delayed-label join and a policy for impressions whose label has not arrived yet. All of this data is simulated.

### Serving and deployment

| | Server model | Mobile model |
| --- | --- | --- |
| Trees, max depth | 200, 6 | 40, 4 |
| ONNX file size | 422 KB | 45 KB |
| Scoring 1 ad, p50 | 7 µs | 5 µs |
| Scoring 20 ads, p50 | 111 µs | 12 µs |
| AUC | 0.806 | 0.801 |
| Max difference from scikit-learn | 6e-4 | 3e-4 |

The full `/rank` request with 20 candidates, including feature lookups and the auction, takes 0.34 ms at p50 and 0.77 ms at p99 inside the service ([reports/serving_benchmark.json](reports/serving_benchmark.json)).

### ONNX int8 quantization: dynamic quantization does not apply to trees

The usual int8 recipe, ONNX Runtime dynamic quantization, assumes MatMul or Gemm weights. The server and mobile exports are a single ai.onnx.ml TreeEnsembleClassifier node with no quantizable ops: split thresholds and leaf weights live in float attributes. `quantize_dynamic` with QInt8 fails on both graphs (`ValueError: Failed to find proper ai.onnx domain`), and `adrank/quantization.py` records that outcome instead of hiding it.

What int8 can mean here is an int8 grid over those attributes: branch thresholds quantized per feature (255 levels between that feature's min and max threshold) and leaf weights on one symmetric grid (127 levels each side of zero), dequantized back into float attributes so the graph still runs. `python bench/onnx_quantization.py` trains the same server and mobile tree shapes on a simulated feature table with the same 15 columns (160,000 train rows, 40,000 test rows, 5.0% CTR) and measures parity ([reports/onnx_quantization.json](reports/onnx_quantization.json)). Absolute AUC is from that table, not the pipeline run above. The parity deltas are the result:

| Model | Variant | Size | AUC | Mean / max prob. diff vs fp32 | Scoring 20 ads, p50 |
| --- | --- | --- | --- | --- | --- |
| Server | fp32 | 436 KB | 0.737248 | - | 70 µs |
| Server | int8 grid | 436 KB | 0.737374 | 0.00142 / 0.1115 | 72 µs |
| Server | fp32, hitrates dropped | 378 KB | 0.737248 | 0 / 0 | 70 µs |
| Mobile | fp32 | 45 KB | 0.735156 | - | 20 µs |
| Mobile | int8 grid | 45 KB | 0.735302 | 0.00029 / 0.0450 | 20 µs |
| Mobile | fp32, hitrates dropped | 39 KB | 0.735156 | 0 / 0 | 20 µs |

- AUC parity holds. The int8 grid moves AUC by about +0.0001 on both models, which is noise at 40,000 test rows. Mean probability movement is small, but the max is not: a row sitting next to a shifted threshold falls into a different leaf, so individual predictions can move by 0.11 on the server model even while ranking is unchanged. That matters for auction pricing, which uses the probability itself.
- The int8 grid does not shrink the file or speed up inference. Attributes are still floats in the protobuf and the runtime still walks the same trees. Packed int8 storage of the quantized attributes would be about 11.8 KB instead of 47.0 KB on the server model and 1.3 KB instead of 4.9 KB on mobile, but realizing that needs a custom sidecar format and a loader that rebuilds the graph, for a saving gzip already beats: the fp32 files compress to 67 KB and 6.5 KB.
- The free win is dropping `nodes_hitrates`, which the export carries but scoring does not use. Removing it changes no prediction, exactly 0 diff, and cuts 13% of both files. It stays in the shipped export for now because the parity check, not this bench, should gate a serving change.
- Conclusion: do not quantize these tree models. Int8 dynamic quantization is for the deep ranker's MatMul layers if that model is ever served. For the trees, gzip for transfer and dropping hitrates are the honest size levers.

### Two-tower retrieval: candidate generation before ranking

Ranking used to score 20 random ads per request. `adrank/retrieval.py` adds the missing first stage: a user tower over the 16-category content-view share vector plus user aggregates, an ad tower over category, a learned advertiser embedding, log bid, and ad aggregates, both ending in 32-dim L2-normalized embeddings. Training uses 6,789 clicked pairs from days 7-11 with in-batch negatives and a logQ correction from training-period exposure share, so frequently shown ads are not rewarded for being shown. Search is exact brute force over all 2,000 ad embeddings, labelled exact, not approximate: at this inventory size exact search takes 0.08 ms p50 per query, so an ANN index would only add recall loss. Exact search is the reference a future IVF or HNSW index must be graded against. `python bench/retrieval.py` measures recall against the true click model oracle and retrieve-then-rank end to end ([reports/retrieval.json](reports/retrieval.json)):

| Metric, 2,000 sampled users | Result |
| --- | --- |
| Recall@10 vs true-CTR oracle top 10 | 0.024 |
| Recall@50 vs true-CTR oracle top 50 | 0.160 |
| Recall@100 vs true-CTR oracle top 100 | **0.255** (random: 0.050) |
| Oracle top 10 captured inside retrieved 100 | 0.290 |
| Exact search latency, k=100, p50 / p99 | 0.078 ms / 0.116 ms |
| Index size, 2,000 x 32 float64 | 512 KB |

End to end on 10,000 simulated day-14 requests, same requests in every arm, candidates reranked by the calibrated GBDT (day-13 AUC 0.807) and priced by the GSP auction:

| Candidates | CTR | Clicks / 1,000 req | Revenue / 1,000 req |
| --- | --- | --- | --- |
| Random 20 (previous system) | 8.76% | 263 | $229 |
| Retrieved top 20 | 15.56% | 467 (+78%) | $1,135 (+395%) |
| Retrieved top 100 | 17.26% | 518 (+97%) | $1,257 (+448%) |

- Recall is graded against the oracle, not against search. The oracle top 10 is dominated by hidden ad quality the towers can only estimate from noisy ad CTR aggregates, which is why recall@10 is low while recall@100 is 5x random. Retrieval does not need the exact top 10, it needs a candidate set the GBDT can rerank, and the end-to-end table is that test.
- The revenue delta is large because the baseline is weak and the marketplace is simulated: random candidates rarely contain a high-bid, high-affinity ad, while retrieval concentrates exactly those, and GSP second prices rise with candidate quality. A real system retrieving against an already-personalized baseline would see a far smaller delta. Do not read +448% as a production expectation.
- Limits: 2,000-ad simulated inventory, exact search only, retrieval not yet wired into `/rank`, tower inputs refreshed at day 14 from a model trained on the day-7 snapshot, and the logQ correction approximates exposure share rather than the true per-request logging propensity.

### Budget pacing: advertiser budgets spread across the day

Advertisers now have daily budgets in the simulated marketplace. `adrank/pacing.py` shades each advertiser's bids by a multiplier in [0.02, 1.0] driven by spend so far versus a traffic-weighted target curve (evening peak, early-morning trough): ahead of target the multiplier falls, behind target it rises back toward 1.0. The multiplier never exceeds 1.0, so a shaded bid never exceeds the stated max CPC, and the GSP price is capped at the shaded bid. An exhausted advertiser is excluded from the auction, and charges are capped at the remaining budget, so spend never exceeds budget. `python bench/budget_pacing.py` replays one simulated day (24,000 requests, same request stream in every arm) with budgets set at 55% of a pilot unpaced day's spend per advertiser, floored at the 25th percentile, so budgets bind: total budget $3,369.46 across 200 advertisers, median $14.54 ([reports/budget_pacing.json](reports/budget_pacing.json)):

| Arm | Spend | Clicks | Clicks / $ spent | Spend-curve variance vs target | Peak-hour (18-22) spend share | Advertisers exhausted | Median exhaustion hour |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Unpaced, hard stop only | $3,349.06 | 5,056 | 1.510 | 0.291 | 7.4% | 189 / 200 | 17.25 |
| Paced, gain 2 | $3,261.10 | 6,416 | 1.967 | 0.074 | 27.7% | 69 / 200 | 23.12 |
| Paced, gain 6 | $3,290.61 | 6,181 | 1.878 | 0.054 | 28.7% | 78 / 200 | 23.14 |

- Unpaced, budgets burn early: 189 of 200 advertisers exhaust, median at hour 17.25 among those that do, and only 7.4% of spend lands in the 18:00-22:59 peak. At gain 6, spend-curve variance against the traffic-weighted target falls 82% (0.291 to 0.054), peak share rises to 28.7%, and 78 advertisers exhaust, median at hour 23.14.
- Pacing is not free for the platform. Shading lowers GSP prices, so advertisers get 24% more clicks per dollar spent at gain 6 (1.510 to 1.878) and 22% more clicks overall, while platform revenue falls 1.7% ($3,349.06 to $3,290.61) because some budget goes unspent by midnight. Gain 2 trades more revenue for more clicks than gain 6. Which gain is right depends on whether the platform prices for revenue today or advertiser return, and the bench reports both sides instead of picking.
- Limits: simulated marketplace, simulated budgets calibrated so they bind, one replayed day, candidates are random ads ranked by true CTR (pacing mechanics, not pCTR model quality), and pacing is not yet wired into `/rank`. The first hour still overshoots the target share because the multiplier starts at 1.0 and the controller only reacts after spend lands.

### Shadow scoring and canary rollout

A candidate model now has two stages before it serves everyone, in `adrank/deployment.py`. Shadow: the candidate scores the same requests as the champion, but its scores never reach the auction, so placements are the champion's unchanged while disagreement is recorded. Canary: a stated share of users routes to the candidate by a hash of the user id salted with the candidate version, independent of the A/B experiment salt, so membership is stable per user, ramping the share only adds users, and a new candidate version reshuffles who goes first. Rollback is a switch on the controller, flipped by hand or automatically when canary calibration alerts under the `adrank/drift.py` bands; it routes everyone back to the champion and stops shadow scoring until an operator explicitly restarts.

`python bench/shadow_canary.py` runs simulated requests (2,000 requests x 20 candidates, logistic champion and a perturbed-weight candidate, so disagreement size is an assumption, not a measurement of a real model) and writes [reports/shadow_canary.json](reports/shadow_canary.json):

- Shadow placements were identical to champion-only placements on all 2,000 requests. Mean absolute pCTR difference was 0.0244 (per-request max difference averaged 0.130), placement overlap averaged 0.858 of 3 slots, and the top slot agreed on 81.9% of requests. The candidate also predicted systematically higher, mean signed difference +0.0155, which shadow surfaces before any user sees it.
- Canary routing over 20,000 user ids routed 202 users at a 1% target share, 1,003 at 5%, and 2,007 at 10% (1.01%, 5.02%, 10.04% realized). Tests pin these exact counts, so a salt or hash change that reshuffles a live canary fails loudly.
- Shadow is not free. Per-request p50 latency went from 0.036 ms champion-only to 0.148 ms with shadow scoring and disagreement metrics, added p50 0.113 ms and added p99 0.185 ms in-process with trivial scorers. At this scale the disagreement computation costs more than the second scoring pass; with the real ONNX model the split would differ, and the bench states that limit instead of extrapolating.
- Rollback detection: a deliberately miscalibrated candidate predicting 0.06 against a 0.03 true click rate rolled back at the first health check allowed to act, 2,000 impressions (the minimum-sample guard), at calibration ratio 1.64 and ECE 0.0235. A healthy candidate predicting 0.03 ran 20,000 impressions without rolling back. Warn-band calibration and sub-minimum samples do not roll back, so the canary does not flap on noise.

Limits: simulated requests and models. The registry and `/rank` wiring below close the persistence gap this section originally stated.

### Model registry: versioned artifacts wired into `/rank`

Deployment is no longer a file path. `adrank/registry.py` is a local-filesystem registry: registering a version copies its ONNX artifact and calibration sidecar into `versions/<version>/` with a `metadata.json` recording git SHA, training data window, AUC, normalized entropy, calibration ratio, ONNX parity diff, the calibration curve, and SHA-256 checksums. Versions are immutable (re-registering the same name raises), and checksums are rechecked whenever serving resolves a version, so a tampered artifact fails loudly instead of serving. `pointers.json` names the champion, the candidate, the previous champion kept as the rollback target, and the deployment state (mode, canary share, rollback reason), written atomically. Promotion is a pointer move, not a file copy.

Serving loads the champion from the registry pointer when a registry is configured (`ADRANK_REGISTRY`, or `create_app(..., registry=...)`); without one it keeps the legacy `artifacts/server_model.onnx` path and reports `model_version: "unregistered"`. `/rank` responses now carry `served_by`, `model_version`, `deployment_mode`, `shadow_scored`, and the shadow `disagreement`, and `GET /deployment` reports the live state. Operator transitions (shadow, canary, rollback, the canary health check) persist to the registry, so a rollback survives a restart instead of resurrecting the candidate, and a promotion takes effect on `reload_from_registry()` without a restart. One interaction is stated plainly: the control arm is never shadow-scored or canaried, so a candidate can only reach treatment users and canary exposure accrues at roughly half the nominal share.

`python bench/model_registry.py` registers two GBDTs trained on a simulated feature table (champion 60 trees on 8k rows, candidate 120 trees on 16k rows), serves them through the registry with no `server_model.onnx` present, and writes [reports/model_registry.json](reports/model_registry.json):

- Registered metadata: champion AUC 0.763451, normalized entropy 0.846737, calibration 0.987, ONNX parity diff 1.8e-5; candidate AUC 0.765188, normalized entropy 0.843432, calibration 0.986, parity diff 2.4e-5, all on the simulated 4k holdout.
- Shadow through `/rank` on 500 treatment requests: placements identical to champion-only on every request, mean absolute pCTR difference 0.0500, placement overlap 0.605, top slot agreement 69.8%. Serving-feature ranges differ from the synthetic training table, so that disagreement size is not representative of a retrained production model; the identical placements are the result.
- Shadow latency through the full rank path: p50 0.129 ms champion-only against 0.327 ms with shadow, added p50 0.198 ms and added p99 0.338 ms in-process on the bench machine.
- Canary at a 5% target share over 20,000 user ids routed 472 of 9,972 treatment users (4.73% of treatment, 2.36% of all users); 531 control users hash into the canary bucket but are never served the candidate, by design. Served-candidate users match the hash exactly in tests.
- Rollback and promotion: a miscalibrated candidate health check (calibration ratio 2.069) rolled the canary back, the rollback persisted in the registry, and serving returned to the champion with shadow off. Promotion then moved the champion pointer to the candidate, kept the old champion as the rollback target, and serving reported the new version after reload.

Limits: a local-filesystem registry for one serving process, not a hosted registry, with no access control or cross-process consistency; candidate scoring errors surface as request errors, so shadow is not fail-open; all data is simulated and the holdout metrics describe the synthetic table, not production.

### Multi-objective ranking and diversity re-ranking

Ranking used to optimize one objective, eCPM = bid x pCTR. `adrank/rerank.py` adds a second objective and slate diversity: base score is expected value per impression, `pCTR * (bid + conversion_weight * pCVR * conversion_value)`, then slots fill greedily MMR-style with a multiplicative penalty per repeat advertiser and per repeat category, plus optional hard caps per advertiser or category (caps relax only when the slate cannot otherwise fill). Weight 0 and penalty 0 reproduce the eCPM order exactly, pinned in tests. The conversion side is a simulated ground-truth model in `adrank/world.py`: pCVR given a click from user-category affinity, an ad conversion-quality term, and creative quality, with conversion value lognormal at a $20 median. That model is an assumption with known truth for grading, not observed advertiser data, and its fields draw from a separate RNG stream so existing click results for a seed are unchanged.

`python bench/multi_objective.py` replays the same 12,000 simulated requests (20 candidates each, oracle true pCTR/pCVR, so it grades mechanics and weights, not model quality) across conversion weights and diversity penalties, reporting expected clicks, conversions, and revenue per 1,000 requests plus distinct advertisers/categories per slate ([reports/multi_objective.json](reports/multi_objective.json)). Pricing stays on plain eCPM GSP along the rerank order, so the conversion weight reorders the slate without inflating what advertisers pay:

| Arm (weight, penalty) | Clicks | Conversions | Conversion value | Revenue | Distinct categories |
| --- | --- | --- | --- | --- | --- |
| eCPM baseline (0, 0) | 304.8 | 110.6 | $2,845 | $239.26 | 2.52 |
| Conversion only (0.05, 0) | 320.1 | 122.2 | $3,707 | $219.21 | 2.45 |
| Operating point (0.05, 0.3) | 315.7 | 120.2 | $3,669 | $216.07 | 2.64 |
| Max diversity (0.05, 1.0) | 295.5 | 110.9 | $3,440 | $186.87 | 3.00 |
| Category cap 1 (0.05, 0.3) | 295.5 | 111.0 | $3,441 | $187.00 | 3.00 |

- At the operating point (weight 0.05, penalty 0.3), expected conversions rise 8.7% and conversion value 29% against eCPM, distinct categories per slate rise from 2.52 to 2.64, and expected revenue falls 9.7%. Revenue is what pays for the other objectives, because pricing does not charge advertisers for the platform's conversion bonus.
- Clicks also rise 3.6% at that point, and that is a property of this simulated world, not a free lunch: the same user-category affinity drives both CTR and CVR, and bids are drawn independent of conversion value, so pushing conversions also pushes affinity. A world where bids already price conversion value would show clicks and revenue both paying.
- Diversity alone costs: penalty 0.3 at weight 0 drops clicks 1.8% and revenue 2.8% to lift distinct categories from 2.52 to 2.71. Max penalty or a category cap of 1 forces 3.00 distinct categories and gives back roughly all the conversion gain. A cap of 2 is nearly free (314.6 clicks, $214.35 revenue, 2.66 categories at the operating point).
- Limits: simulated conversion model and values, oracle pCTR/pCVR, expected values rather than sampled outcomes, one replayed stream, and reranking is not wired into `/rank`. No learned slate ranking or real conversion attribution.

### Serving load test

Concurrent clients against `/rank`, 20 candidates per request, 200 requests
per level, in-process client on a GitHub Actions runner
([reports/load_serving.json](reports/load_serving.json),
`python bench/load_serving.py`):

| Clients | Throughput | p50 | p99 | Errors |
| --- | --- | --- | --- | --- |
| 1 | 311 req/s | 2.49 ms | 3.44 ms | 0 |
| 8 | 293 req/s | 27.12 ms | 36.98 ms | 0 |
| 32 | 233 req/s | 113.54 ms | 253.07 ms | 0 |
| 64 | 249 req/s | 182.70 ms | 323.58 ms | 0 |

Throughput is flat and latency grows linearly with concurrency: the service
is CPU-bound in one Python process, so concurrent requests queue behind the
GIL. The fix is multiple worker processes behind a load balancer, not a
faster model. These are simulated-marketplace, in-process numbers, not
production traffic.

### Distributed training

Data-parallel throughput on a 2-core machine, from `python scripts/train_ddp.py --scaling` ([reports/ddp_scaling.json](reports/ddp_scaling.json)):

| Model | Global batch | 1 process | 2 processes | Speedup |
| --- | --- | --- | --- | --- |
| Default (64 hidden units) | 512 | 111,351 examples/s | 59,663 examples/s | 0.54x |
| Large (1,024 hidden units) | 8,192 | 80,298 examples/s | 108,952 examples/s | 1.36x |

Throughput varies by about 20% between runs on a shared machine. The default model is too small for data parallelism to pay off. Each step does little compute, so the gradient all-reduce dominates and a second process slows training down. The large model does enough work per step to hide the communication and scales well. In both cases, 1 and 2 processes produce the same test AUC to four decimals, because the global batch is held fixed and DDP averages gradients exactly.

### Exploration logging and off-policy evaluation

`python bench/exploration_ipw.py` compares five estimators over eight simulated
worlds (seeds 7–14, 1,500 requests per day, three slots). The logging policy
mixes bid ordering with a uniform random slate 25% of the time, recording the
exact marginal probability of each ad in its slot. The target orders candidates
by bid times a smoothed historical content-interest score. Ground truth is the
expected reward of that policy on the same day-13 requests, from `true_ctr`.

The table shows mean signed error (estimate minus truth), sample variance of
that error across seeds, and mean effective sample size (ESS) out of 4,500
logged impressions per seed. CTR bias is in absolute probability units;
revenue is dollars per impression.

| Estimator | CTR bias | CTR error variance | Revenue bias | Revenue error variance | Mean ESS |
| --- | ---: | ---: | ---: | ---: | ---: |
| naive | -0.04964 | 0.000028 | -0.05100 | 0.000067 | 4500.0 |
| ips | +0.01977 | 0.002274 | +0.03331 | 0.004925 | 68.3 |
| clipped_ips | -0.05995 | 0.000060 | -0.07095 | 0.000090 | 223.5 |
| snips | +0.01634 | 0.002398 | +0.02868 | 0.005129 | 68.3 |
| dr | +0.01188 | 0.002534 | +0.02232 | 0.005118 | 68.3 |

The low ESS for IPS, SNIPS and DR explains their noisy estimates; clipping at
10 raises ESS but biases the estimate downward. This small experiment does not
establish that one estimator always wins. DR uses a GBDT fit and calibrated
before the evaluation day, with no access to true click probabilities.

The same GBDT architecture (60 trees here) is evaluated on independent uniform
exploration traffic on day 13 after training on days 7–11 and calibration on
day 12. Both use the same strictly past seven-day features; IPW weights both
training and calibration towards a uniform candidate policy.

| Model | AUC | Calibration ratio | Normalized entropy |
| --- | ---: | ---: | ---: |
| Unweighted | 0.7629 | 1.0406 | 0.9467 |
| IPW | 0.7164 | 1.0763 | 0.9869 |

IPW changes AUC by -0.0465 and calibration
ratio by +0.0357;
weighting does not improve either metric in these small runs. Exploration
changes expected CTR from 3.325% to
3.333% and expected revenue from
$0.07488 to
$0.06434 per impression
(14.1% revenue cost).

Revenue here is a **fixed-CPC simulation (click times bid)**, not the
generalized second-price auction elsewhere in the pipeline. Marginal
ad/slot propensities identify additive slot rewards, not arbitrary
slate-dependent rewards. ESS is a weight diagnostic, not an independent
sample count (slots in a request are dependent). All results are simulated;
see the [raw report](reports/exploration_ipw.json).

## Architecture

```mermaid
flowchart LR
    Sim[Simulated marketplace] --> Logs[(Impression logs)]
    Sim --> Views[(Content views)]
    Logs --> Spark[Spark feature pipeline]
    Views --> Spark
    Spark --> Train[(Training features)]
    Spark --> Store[(Online feature store)]
    Train --> LR[Spark ML logistic regression]
    Train --> GBDT[Gradient-boosted trees]
    Train --> DDP[Deep ranker, PyTorch DDP]
    GBDT --> ONNX[ONNX export: server and mobile]
    ONNX --> API[FastAPI /rank]
    Store --> API
    API --> Auction[eCPM auction]
    Auction --> AB[A/B test analysis]
```

Data flow: the simulator writes impression logs and content view logs. Spark builds point-in-time features for training and a snapshot of the latest features for serving. The tree model is exported to ONNX. At request time the service looks up features, scores every candidate, ranks by expected value, and prices each slot.

## Tech stack

- Data and features: PySpark, Parquet
- Models: Spark ML, scikit-learn, PyTorch with DistributedDataParallel
- Serving: ONNX Runtime, FastAPI
- Experimentation: NumPy, SciPy
- Tests: pytest, ruff, GitHub Actions

## Project structure

```
adrank/
  world.py          # simulated marketplace: users, ads, bids, and the true click model
  features.py       # Spark feature pipeline with 7-day point-in-time aggregates
  models.py         # Spark ML logistic regression and calibrated gradient-boosted trees
  deep.py           # DLRM-style deep ranker and data sharding for DDP
  metrics.py        # AUC, log loss, normalized entropy, calibration
  onnx_export.py    # ONNX export, parity check, latency benchmark
  feature_store.py  # online feature lookups, batch and per-request
  auction.py        # eCPM ranking and generalized second-price pricing
  assignment.py     # deterministic experiment assignment
  serving.py        # FastAPI ranking service
  experiment.py     # simulated A/B test and its analysis
  sequential.py     # always-valid sequential testing (mSPRT) and peeking simulation
  drift.py          # feature drift (PSI, KS) and calibration drift by day and segment
  streaming.py      # incremental decayed feature updates, batch parity, staleness
  quantization.py   # int8 grid over tree thresholds and leaf weights, dynamic quantization check
  retrieval.py      # two-tower candidate generation, exact search, logQ-corrected training
  pacing.py         # advertiser budget pacing by multiplicative bid shading
  deployment.py     # shadow scoring, canary routing, disagreement metrics, rollback
scripts/
  run_pipeline.py       # run every step and write reports/results.json
  train_ddp.py          # train the deep ranker with torchrun, or benchmark scaling
  benchmark_serving.py  # latency of the /rank endpoint
reports/            # results from the last full run
tests/              # pytest suite
DECISIONS.md        # design choices and why they were made
```

## Simulated marketplace

`adrank/world.py` creates users with interests over 16 content categories, ads from 200 advertisers with hidden creative quality, and bids. The true click probability depends on:

- how interested the user is in the ad's category, with an effect that saturates
- the ad's quality and the user's general activity
- the hour of day, with extra clicks in the evening for strong interests
- the slot, with steeper position bias on Android

The production policy that writes the logs ranks ads by bid with noise, so every ad gets some exposure. The models never see the true click function. It is used only to draw clicks and to report the ceiling.

## Feature pipeline

`adrank/features.py` builds features in Spark from two sources. Every feature for an impression on day d uses only days d-7 to d-1.

| Feature | Source | Description |
| --- | --- | --- |
| user_ctr_7d | Ad logs | User's smoothed click-through rate |
| ad_ctr_7d | Ad logs | Ad's smoothed click-through rate |
| advertiser_ctr_7d | Ad logs | Advertiser's smoothed click-through rate |
| user_cat_ctr_7d | Ad logs | User's click-through rate on ads in this category |
| *_log_imps_7d | Ad logs | Log impression count for each of the four above |
| user_cat_view_share_7d | Content views | Share of the user's views in the ad's category |
| user_log_views_7d | Content views | Log of the user's total content views |
| log_bid, slot, is_android, hour_sin, hour_cos | Request | Bid and context |

CTRs are smoothed toward the global rate with a prior of 50 impressions, so a new ad with 1 click in 2 impressions doesn't look like a 50% CTR ad.

## Models

- **Logistic regression in Spark ML.** Standardized features, trained across Spark partitions. The same code runs on a cluster.
- **Gradient-boosted trees in scikit-learn.** HistGradientBoosting with large minimum leaf sizes, because clicks are rare. Calibrated with isotonic regression on a held-out day, since auction prices depend on the predicted CTR itself.

- **Deep ranker in PyTorch.** A DLRM-style model: embeddings for users, ads, advertisers, and categories, an MLP over the dense features, pairwise dot-product interactions, and a top MLP. See the next section.

Days 0 to 6 only warm up the 7-day features. Days 7 to 11 train, day 12 calibrates, and day 13 is the test set. The A/B test runs on day 14.

## Distributed training

`scripts/train_ddp.py` trains the deep ranker with PyTorch DistributedDataParallel. Launch it with torchrun, one process per worker:

```bash
torchrun --standalone --nproc_per_node 2 scripts/train_ddp.py
```

How it works:

- Every process starts from the same seed, so all replicas begin with identical weights.
- Each epoch, every process draws the same shuffle and takes a disjoint, equal-size shard of it (`adrank/deep.py`). Equal shards mean every process runs the same number of steps, which DDP requires.
- On each backward pass, DDP averages the gradients across processes with an all-reduce, so every replica takes the same optimizer step.
- The global batch stays fixed as processes are added, and each process gets global batch / processes examples. Training with N processes then follows the same optimization path as one process.
- On CPU the backend is gloo. On a GPU cluster the same script picks nccl.

`tests/test_deep.py` checks the core property directly: 3 steps of 2-process DDP, each process on half of every batch, end with the same weights as 3 single-process steps on the full batch, to within 1e-5.

## Serving

Start the service after running the pipeline:

```bash
uvicorn adrank.serving:app
```

```bash
curl -X POST localhost:8000/rank -H 'Content-Type: application/json' -d '{
  "user_id": 42, "hour": 20, "device": "ios",
  "candidates": [
    {"ad_id": 7, "advertiser_id": 3, "category": 5, "bid": 1.2},
    {"ad_id": 19, "advertiser_id": 8, "category": 2, "bid": 0.9}
  ]}'
```

| Method | Path | Description |
| --- | --- | --- |
| POST | /rank | Score candidates, run the auction, and return the winning ads with pCTR, eCPM, and cost per click |
| GET | /health | Health check |

Each user is assigned to an experiment arm by hashing their id. Unknown users and ads fall back to the same priors the offline pipeline uses.

## Experiment analysis

`adrank/experiment.py` analyzes per user, because the user is the unit of randomization:

- relative lift with a delta-method confidence interval and a Welch t-test
- CTR as a ratio metric, with its own delta-method variance
- a chi-square sample ratio mismatch check
- CUPED variance reduction using pre-period content views
- an A/A run to confirm the analysis does not find effects that are not there

`adrank/sequential.py` covers the other way experiments go wrong in practice: reading the dashboard every day. It returns an always-valid p-value and a confidence sequence for the difference in per-user means, so a test can be peeked at after every batch and stopped the first time the p-value reaches alpha, with the false-positive rate still controlled. The simulation in `bench/sequential_peeking.py` measures the naive alternative on the same runs.

## Drift and calibration monitoring

`adrank/drift.py` watches the model after it ships. Each monitored day is compared with the pooled reference window the model was trained and calibrated on:

- Feature drift per feature: PSI over reference-quantile bins (one bin per value for binary and categorical features, so a share shift in `is_android` is visible) and the two-sample KS statistic, which needs no binning and catches shifts inside PSI bins.
- Calibration drift overall and by segment (device and slot in the simulation): predicted clicks over observed clicks, and ECE over equal-width probability bins. Segment cuts matter because an overall ratio near 1.0 can hide one segment overpredicting and another underpredicting, and auction prices depend on predicted CTR directly, so miscalibration misprices even when ranking is unchanged.
- Warn and alert thresholds on every metric, and a JSON report per day with an alerts list, worst first. `bench/drift_monitoring.py` simulates stable days plus one drifted day and writes `reports/drift_monitoring.json`, so the false-alarm behavior of the thresholds is measured on stable data instead of assumed.

## Streaming feature updates

`adrank/streaming.py` is the online counterpart to the daily Spark aggregates. Each impression decays the entity state to the event time (48-hour half-life), then adds one impression and the click, for the same four aggregates the batch pipeline builds. Reads decay state to the query time and apply the same prior smoothing, so unseen entities return the global CTR exactly as offline. `batch_point_in_time` recomputes the same decayed definition from the raw log with only events before the query time, and `consistency` diffs the two; `bench/streaming_features.py` runs that check at every day boundary of a simulated stream and reports update latency and feature staleness against a daily batch snapshot. Decayed features are a different definition from the 7-day windowed ones the current model trains on, so this is the update and parity machinery, not a drop-in serving swap.

## Running locally

1. Spark needs Java 17 or 21. Check with `java -version`.

2. Clone the repo and install dependencies:

   ```bash
   git clone https://github.com/HridaySainathuni/ads-ranking-pipeline.git
   cd ads-ranking-pipeline
   pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

   The first line installs the CPU build of PyTorch, which is much smaller than the default GPU build. Skip it on a GPU machine.

3. Run the pipeline:

   ```bash
   python scripts/run_pipeline.py --small   # about 30 seconds
   python scripts/run_pipeline.py           # full size, about a minute
   ```

   This writes data to `data/`, models and the feature store to `artifacts/`, and results to `reports/results.json`.

4. Train the deep ranker with 2 processes, and optionally benchmark scaling:

   ```bash
   torchrun --standalone --nproc_per_node 2 scripts/train_ddp.py
   python scripts/train_ddp.py --scaling
   ```

5. Optionally, benchmark the service:

   ```bash
   python scripts/benchmark_serving.py
   ```

6. Optionally, rerun the sequential-testing and drift-monitoring simulations:

   ```bash
   python bench/sequential_peeking.py
   python bench/drift_monitoring.py
   python bench/streaming_features.py
   python bench/onnx_quantization.py
   python bench/retrieval.py
   ```

## Tests and CI

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
```

The tests cover point-in-time correctness with exact values, auction pricing, assignment balance, the experiment statistics, always-valid sequential inference under simulated peeking, exact PSI, KS, and ECE values plus drift detection on a simulated drifted day, exact streaming decay math and parity against batch point-in-time recomputation, ONNX parity with scikit-learn, int8 grid AUC parity and the dynamic quantization failure on tree graphs, two-tower embedding normalization, exact-search top-K against brute force, cold-entity priors, and category-match learning, budget pacing (budget never exceeded, multiplier direction, exhausted advertiser wins nothing, unpaced auction unchanged, paced spend smoother on a fixture), shadow and canary deployment (exact canary routing counts, shadow placements identical to champion-only, rollback switch and calibration-alert rollback, warn and small samples hold), multi-objective reranking (weight 0 is exactly eCPM, hand-computed combined scores, exact MMR penalty and category-cap fixtures, dominated duplicate never above its original, maximal penalty repeats no advertiser when alternatives exist), exploration logging and off-policy evaluation (hand-computed marginal propensities, empirical exploration frequency, known-value IPS/SNIPS/DR estimators, clipping, zero-propensity exclusion, weighted calibration), parity between the batch and online feature paths, the API, data sharding, and DDP equivalence with single-process training. GitHub Actions runs lint, tests, a small pipeline run, and a 2-process DDP training run on every pull request and on pushes to main.

## Limitations

- The marketplace is simulated. The numbers show that the pipeline works and how its parts interact, not how a model would perform on a real platform.
- The A/B lift is large because the control policy has no personalization. A real test would compare two personalized models and expect a much smaller lift.
- Spark runs in local mode, and DDP runs as 2 processes on one 2-core machine. The code is written for a cluster, but it has not run on one. The scaling numbers show where data parallelism helps, not how it scales across nodes.
- Sequential inference uses a plug-in variance, so its guarantee is the normal approximation. The peeking numbers come from simulated Bernoulli users at a fixed 5% CTR, not from the full marketplace simulation.
- Drift monitoring is proven on a simulated drifted day with a known cause, not on production traffic. Its thresholds are heuristics tuned for 20,000 impressions a day, and small segments warn from noise, so they need retuning at a different scale.
- The deep ranker is not served. The service uses the tree model, which is as accurate here and much faster to score.
- Int8 quantization is measured on a simulated feature table with the same tree shapes, not on the pipeline artifacts. Dynamic quantization does not apply to TreeEnsemble graphs, and the int8 grid result is accuracy parity only: no file-size or latency saving is claimed, because the dequantized graph is still fp32.
- Streaming features are proven for update math, parity, and staleness on a simulated stream, not wired into serving. Click labels arrive with the impression, where real labels lag, and the decayed definition differs from the 7-day window the served model trains on, so adoption needs retraining and a delayed-label join first.

## Next steps

- Wire retrieval into `/rank` and add an ANN index graded against exact search once inventory size makes exact search bind.
- Wire budget pacing into `/rank` with per-advertiser budget state in serving.
- Evaluate exploration and inverse propensity weighting at larger sample sizes before adopting them in the main pipeline.

[docs/ROADMAP.md](docs/ROADMAP.md) plans these and the rest of the advanced
features by job family, with implementation sketches, tests, bench scripts,
and a ranked top 5.

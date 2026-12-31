# Decisions

This file records the significant choices in this repo, the alternatives considered, and why each choice won. Read it before changing a decision.

## Simulate the marketplace instead of using a public dataset

Choice: generate ad logs and content views from a world with a known click model (adrank/world.py).
Alternative: train on a public click log such as Criteo or Avazu.
Why: public click logs are anonymized feature hashes with no users, no bids, and no way to show a different ad and see what happens. A simulated world keeps the true click probability of every ad, so the repo can run a real A/B test on ranking and report the best possible model as a ceiling. The tradeoff is that the results describe this world, not a real platform.

## Point-in-time features from a 7-day window

Choice: every feature for an impression on day d uses only events from days d-7 to d-1.
Alternative: compute aggregates over the whole log, or over a window that includes day d.
Why: any feature that includes the same day's clicks leaks the label and inflates offline metrics. The online store uses the same window ending the day before serving, so offline and online features match. tests/test_features.py checks this with exact numbers.

## Smooth CTR features toward the global rate

Choice: CTR features are (clicks + 50 x global CTR) / (impressions + 50).
Alternative: raw CTR, or a separate count feature only.
Why: most users and many ads have few impressions, and a raw CTR of 1/1 is noise. The prior pulls small samples toward the average, and the impression count is kept as its own feature so the model can tell how much to trust it.

## Organic content views as a feature source

Choice: add the share of each user's recent content views that fall in the ad's category.
Alternative: rely on ad impression history alone.
Why: users see a few ads a day but view a lot of organic content, so interest signals from content are far denser than ad clicks. This feature does most of the work of personalizing ads.

## Train on slot, score at slot 0

Choice: slot is a training feature, and every candidate is scored as if it were in the top slot.
Alternative: leave slot out, or score each ad at the slot it would land in.
Why: lower slots get fewer clicks regardless of the ad. Training with slot lets the model separate position bias from ad quality. Scoring everything at slot 0 compares ads fairly before the auction decides where they go.

## Two models: Spark ML baseline and scikit-learn trees

Choice: a logistic regression in Spark ML and a gradient-boosted tree model in scikit-learn.
Alternative: one model, or trees in Spark ML.
Why: the logistic regression trains across Spark partitions, so it shows the distributed path and gives a strong linear baseline. Trees capture interactions in this world, such as position bias being stronger on Android and interest effects that saturate. HistGradientBoosting exports cleanly to ONNX, which Spark ML trees do not.

## Isotonic calibration stored as two arrays

Choice: calibrate the tree model with isotonic regression on a held-out day, and save the curve as two arrays applied with np.interp.
Alternative: wrap the model in CalibratedClassifierCV and export the whole thing.
Why: auction prices depend on predicted CTR directly, so the predictions must be calibrated, not just ranked well. Storing the curve separately keeps the ONNX graph to the trees alone and makes the calibration step easy to inspect.

## Float32 inputs everywhere

Choice: the tree model trains and predicts on float32 inputs.
Alternative: train on float64 and cast to float32 only for ONNX.
Why: ONNX runs in float32. A model trained on float64 learns split thresholds that float32 inputs can land on the wrong side of, which made the first export differ from scikit-learn by up to 0.03 in raw score. Training on float32 brought the difference under 1e-6.

## A smaller model for on-device ranking

Choice: export a 40-tree, depth-4 model next to the 200-tree, depth-6 server model.
Alternative: one model for all targets.
Why: on a phone, model size and latency matter more than the last bit of accuracy. The report shows exactly what the smaller model gives up, so the choice is a measured tradeoff.

## Two feature lookup paths with a parity test

Choice: feature_frame for large batches and online_features for single requests.
Alternative: one pandas path for both.
Why: building a DataFrame for each request took about 9 ms at p50. Plain dictionary lookups take under 0.4 ms for 20 candidates. A test checks that both paths produce identical features, so the faster path cannot drift.

## Randomize by user, analyze per user

Choice: assign arms by hashing the user id with the experiment name, and compute every metric per user.
Alternative: randomize per request, or treat each impression as independent.
Why: the same user sees many requests, so impressions within a user are correlated. Treating them as independent understates the variance and overstates significance. CTR is a ratio of per-user sums, so its interval uses the delta method.

## CUPED on pre-period content views

Choice: use each user's content views in the week before the test as the CUPED covariate.
Alternative: pre-period ad clicks.
Why: pre-period clicks are too sparse to explain much variance. Content views measure the same underlying activity with far more data, and the treatment cannot affect them because they happened before the test.

## Check the analysis with an A/A test

Choice: run the same simulation with both arms on the control policy.
Alternative: trust the statistics.
Why: an analysis that finds effects in an A/A test is broken. Running one is cheap and catches mistakes in assignment and variance estimates.

## Deep ranker trained with DDP, held to the same global batch

Choice: a DLRM-style PyTorch model trained with DistributedDataParallel, where the global batch stays fixed and each process gets an equal share of it.
Alternative: a fixed batch per process, so the global batch grows with the number of processes.
Why: with a fixed global batch, adding processes changes speed but not the optimization, so results at different process counts can be compared directly. A test checks that 2-process training ends with the same weights as single-process training. Growing the global batch is the usual choice for pure throughput, but it needs learning rate retuning at every scale.

## One training epoch for the deep ranker

Choice: train the deep ranker for a single pass over the data.
Alternative: train for several epochs with stronger regularization.
Why: test AUC peaked after the first epoch and fell sharply after that, from 0.796 to 0.734 by the third epoch, even with weight decay on the embeddings. Click models with ID embeddings often overfit this way once they see the same examples twice.

## Keep the tree model in production

Choice: serve the gradient-boosted tree model, not the deep ranker.
Alternative: serve the deep ranker.
Why: on this data the two have the same AUC, and the tree model scores 20 ads in about 0.1 ms through ONNX. The deep ranker would add latency and a second runtime for no gain. It is the better base to build on once there is enough data per user to learn good embeddings.

## Report scaling for a small and a large model

Choice: the scaling benchmark measures the default model and a compute-heavy version.
Alternative: report only the default model.
Why: the default model gets slower with 2 processes, and reporting that alone would hide where data parallelism does help. Showing both makes the tradeoff clear: DDP pays off once compute per step outweighs the all-reduce.

## Always-valid sequential testing over alpha spending

Choice: mixture sequential probability ratio test (mSPRT) always-valid p-values and confidence sequences in adrank/sequential.py, with tau set to the smallest effect worth detecting before any data is read.
Alternative: alpha spending (for example O'Brien-Fleming boundaries) at a pre-specified schedule of looks, or simply forbidding peeking.
Why: alpha spending needs the number and timing of looks and the maximum sample size fixed in advance, and the guarantee breaks if the schedule slips. The mSPRT guarantee holds at any look, including looks nobody planned, which matches how experiment dashboards are actually read. The cost is real and measured in reports/sequential_peeking.json: the confidence sequence is about 1.56x as wide as a fixed-horizon interval at the same sample size, power at a +10% relative effect is 76.8% against 94.3% for a single final read, and the false-positive rate comes in at 1.9% against the 5% budget, so the test is conservative. In exchange, naive peeking at 50 looks runs a 32.7% false-positive rate on the same simulated data, and the always-valid rule can stop early, at a median of 26,000 users per arm under that effect instead of the full 50,000. The variance is plug-in, so the guarantee is the normal approximation, stated in the README rather than claimed as exact.

## PSI and KS for feature drift, calibration by segment

Choice: monitor each day against a pooled reference window with PSI and the two-sample KS statistic per feature, plus calibration ratio and ECE overall and by segment, with warn and alert thresholds in `adrank/drift.py`. The report is plain JSON with an alerts list, worst first.
Alternative: a single offline metric such as AUC on the latest labeled day, or significance tests (for example a KS p-value) per feature.
Why: AUC needs labels, lags a day or more, and does not say what moved. A p-value at tens of thousands of impressions a day rejects for shifts too small to matter, so it measures sample size more than drift. PSI says how much mass moved between bins and has settled rules of thumb (warn at 0.10, alert at 0.25), while KS needs no binning and catches shifts inside PSI bins. Calibration is cut by segment because the overall ratio can look fine while one segment misprices: in the simulated drifted day in `reports/drift_monitoring.json`, overall calibration alerts at 1.48 predicted over observed, Android alerts at 1.78, and iOS stays ok at 0.98, which points the fix at Android instead of a global recalibration. The control feature that did not move, ad_ctr_7d, stays ok at PSI 0.0001, and the 6 stable days produce no alerts, with a largest PSI of 0.0012. The cost is visible in the same report: one stable day warns on a slot segment at ratio 0.86 from segment noise, so warn logs and only alert pages. Thresholds are heuristics tuned for 20,000 impressions a day, stated as such rather than dressed up as tests.

## Exponential decay for streaming features, parity against decayed batch

Choice: online aggregates in `adrank/streaming.py` decay exponentially with a 48-hour half-life, keep the batch pipeline's prior smoothing, and are checked against `batch_point_in_time`, a from-scratch recomputation of the same decayed definition using only events before the query time.
Alternative: maintain the exact 7-day uniform window online with per-entity event queues, or check parity against the existing Spark windowed features.
Why: a sliding window needs every event retained until it expires and still drops an event's full weight at the edge; decayed state is three numbers per entity, updates in about 3.3 microseconds per event in `reports/streaming_features.json`, and weights recent behavior smoothly. Late events fold in exactly because decay is linear, so arrival order cannot change the state, which a queue-based window also gets but at higher memory cost. The cost is a definition change: decayed features are not the 7-day windowed features the served model trains on, so parity is claimed only against the decayed batch definition (max CTR error 4.7e-16 over 169,659 entities), and adopting them means retraining on decayed point-in-time features. Staleness improves by roughly the snapshot lag, about 24 hours at the median for ads and advertisers against a day-old batch snapshot, but the median user x category feature is still 70.6 hours old because those pairs are sparse; streaming fixes lag, not sparsity. The 48-hour half-life is a starting point, not tuned against model quality, and click labels are assumed to arrive with the impression.

## No int8 quantization for the tree models

Choice: keep serving the fp32 TreeEnsemble ONNX exports. `adrank/quantization.py` measures an int8 grid over branch thresholds and leaf weights, and records that ONNX Runtime dynamic quantization fails on these graphs, but neither is wired into serving.
Alternative: ship a custom int8-packed sidecar format with a loader that rebuilds the graph, or re-export the trees as MatMul-shaped computation so dynamic quantization applies.
Why: dynamic quantization needs MatMul or Gemm weights and a TreeEnsemble node has none, thresholds and leaf weights are float attributes. The int8 grid keeps AUC parity on a simulated feature table (server 0.737248 fp32 against 0.737374 int8 grid, mobile 0.735156 against 0.735302, in `reports/onnx_quantization.json`) but individual probabilities move up to 0.11 when a row crosses a shifted threshold, and auction prices use the probability itself. It also saves nothing as shipped: the dequantized file is the same size and latency is unchanged, and gzip already compresses the fp32 server file from 436 KB to 67 KB, more than int8 packing the float attributes would. Dropping the unused nodes_hitrates attribute is a free 13% with exactly zero prediction change, and is the size change worth making first. Int8 dynamic quantization belongs to the deep ranker's MatMul layers if that model is ever served.

## Exact search over an ANN index for two-tower retrieval

Choice: two-tower retrieval in `adrank/retrieval.py` serves exact brute-force inner-product search over all ad embeddings, labelled exact. User tower inputs are content-view category shares plus user aggregates; ad tower inputs are category, a learned advertiser embedding, log bid, and ad aggregates. Training uses clicked pairs from days 7-11, in-batch negatives, and a logQ correction from training-period exposure share.
Alternative: an IVF or HNSW approximate index, as the roadmap sketch allowed.
Why: the simulated inventory is 2,000 ads and exact search measures 0.078 ms p50 per query in `reports/retrieval.json`, so approximation buys nothing and costs recall. The honest claim at this size is exact search as the reference an ANN index must later be graded against, not an ANN tradeoff that does not bind. Recall is therefore measured against the true click model oracle (recall@100 0.255 against 0.050 random), and the stage is judged end to end: retrieved top 100 reranked by the GBDT roughly doubles clicks over random 20 candidates in simulation, with the weak-baseline and simulated-marketplace caveats stated in the README. The logQ correction uses exposure share, an approximation to the true per-request logging propensity, which the exploration logging work (issue #8) would replace with recorded propensities.

## Multiplicative bid shading for budget pacing, capped at the unshaded bid

Choice: `adrank/pacing.py` gives each advertiser a daily budget and a pacing multiplier in [0.02, 1.0], updated every 100 requests by `exp(gain * (target_fraction - spent_fraction))` against a traffic-weighted target spend curve. The shaded bid enters the existing GSP auction, so the winner pays at most its shaded bid, at or below its stated max CPC. Exhausted advertisers are excluded before ranking and charges are capped at the remaining budget, so spend never exceeds budget. Gain 0 is the unpaced baseline and reproduces the unpaced auction exactly.
Alternative: a PID controller on spend rate, or probabilistic throttling (dropping the advertiser from a share of auctions).
Why: multiplicative update is one line of controller math with a stated bound, reacts in log space so a 2x overspend and a 2x underspend move the multiplier symmetrically, and keeps every auction a real auction instead of a coin flip that wastes the slot. PID adds integral and derivative state that needs anti-windup care at the budget boundary for no measured gain at this scale. Capping the multiplier at 1.0 is the pricing decision: pacing can only shade a bid down from the advertiser's stated max CPC, never inflate it, so no winner ever pays above what it bid. The cost shows in `reports/budget_pacing.json`: at gain 6 on the simulated replayed day, spend-curve variance against target falls from 0.291 to 0.054 and median exhaustion moves from hour 17.25 to 23.14, clicks rise 22%, but platform revenue falls 1.7% because shaded prices are lower and some budget goes unspent. Budgets there are calibrated at 55% of a pilot day's spend so they bind, an assumption stated in the bench, not observed advertiser behaviour.

## Shadow first, then a version-salted canary, rollback as a switch

Choice: a candidate model deploys through `adrank/deployment.py` in two stages. Shadow scoring runs the candidate on the same requests as the champion without letting its scores reach the auction, recording pCTR disagreement, placement overlap, and the added latency of the second pass. Canary then routes a stated share of users to the candidate by hashing the user id with the candidate version as salt, separate from the A/B experiment salt in `adrank/assignment.py`. Rollback is a controller switch, manual or automatic on a calibration alert from `adrank/drift.py` once a minimum sample is in; warn and small samples hold, and only an explicit operator restart clears a rollback.
Alternative: ship the candidate to everyone and watch the drift monitor, or route the canary by reusing the experiment arm (treatment users get the candidate).
Why: shadow answers "how different are its placements" with zero user exposure, and in `reports/shadow_canary.json` it surfaces a systematic +0.0155 mean signed pCTR shift and 0.858 placement overlap on simulated requests before anyone is served by the candidate. Reusing the experiment arm would confound the canary with the A/B readout and expose the same users first on every release; the version salt keeps canary membership independent of arm (tests check the split across arms) and reshuffles per candidate, while the fixed bucket makes ramps monotone, users only join as the share grows. Exact routed counts (202 / 1,003 / 2,007 of 20,000 at 1% / 5% / 10%) are pinned in tests so a hash change cannot silently reshuffle a live canary. The costs are stated in the same report: shadow added 0.113 ms at p50 in-process with trivial scorers, most of it disagreement metrics rather than scoring, and rollback detection waits for the 2,000-impression minimum, so a bad candidate serves its canary share for at least that many impressions. The controller is in-process state with no registry or persistence yet; issue #11 tracks that wiring, and this slice does not claim it.

## Expected-value score with explicit weight, MMR over constrained optimization at 3 slots

Choice: `adrank/rerank.py` ranks by `pCTR * (bid + conversion_weight * pCVR * conversion_value)` and fills the 3 slots greedily, multiplying a candidate's score by `(1 - penalty)` per repeat advertiser and per repeat category already in the slate, with optional hard caps per advertiser/category that relax only to fill the slate. The conversion model is ground truth in `adrank/world.py` (`true_cvr`: affinity, ad conversion quality, creative quality; value lognormal, $20 median), drawn from a separate RNG stream so click fields for a seed are bit-identical to before. Pricing in the bench stays on plain eCPM GSP along the rerank order.
Alternative: constrained slate optimization (maximize total expected value subject to diversity constraints, solved exactly over 20 candidates choose 3), or pricing on the full expected-value score so revenue rises with the weight.
Why: at 3 slots greedy MMR is one pass with a weight a human can reason about, penalty 0 and weight 0 collapse exactly to today's eCPM order (test-pinned), and the tradeoff curve is measured instead of asserted. Exact constrained optimization buys little at this slate size and hides the tradeoff inside a constraint set. Pricing on the inflated score was tried first and manufactured revenue: advertisers would pay for the platform's conversion bonus up to their bid clip, which is a pricing-rule artifact, not value created. Keeping eCPM pricing makes revenue the honest cost column. In `reports/multi_objective.json`, weight 0.05 with penalty 0.3 gains 8.7% expected conversions and 29% conversion value and lifts distinct categories per slate from 2.52 to 2.64, at 9.7% expected revenue; clicks rise 3.6% only because affinity drives both CTR and CVR in this simulated world while bids ignore conversion value, stated in the README rather than claimed as a general result. The weight can double count value a rational bid already reflects; that is why it is an explicit swept knob starting at 0, not a constant baked into the score.

## Epsilon-greedy slate exploration and marginal off-policy evaluation

Choice: preserve the original noisy-bid logger by default; opt into exploration
with a mixture of stable bid order (probability 1-epsilon) and a uniform
permutation of distinct candidates (probability epsilon). For a candidate in
a specific slot its marginal propensity is epsilon/K + (1-epsilon) times
the indicator that it occupies that greedy slot. Position is retained in the
log and in the reward model because click probability depends on the slot.
The candidate sets and full marginal distributions are retained for support
checks and evaluation; positive epsilon gives every candidate support.

Alternative: sequential softmax over remaining ads, or multiplying conditional
propensities into a joint slate likelihood. Why: the mixture has a simple
closed-form marginal distribution; the simulator has additive slot rewards
and no cross-ad click interactions, so marginal weights avoid unnecessary
joint-slate variance. Fixed CPC equal to bid keeps the revenue reward additive;
counterfactual generalized second-price revenue requires separate treatment of
slate-dependent prices and is not claimed here.

Use epsilon=0.25 and clip OPE weights at 10 as an illustrative bias/variance
tradeoff (unclipped target-action weights can reach 80 with 20 candidates).
Report IPS, clipped IPS, SNIPS and DR with ESS, without claiming clipping
is unbiased. GBDT training/calibration uses uniform-target weights
(1/K)/propensity; these are bounded by 1/epsilon. The independent uniform
test day measures performance on that distribution. The benchmark uses
point-in-time FeatureStore snapshots and the existing sklearn GBDT; Spark
imports are kept local to Spark-only functions to permit this CPU benchmark.
Eight seeds expose the small effective sample size and the measured training
and exploration tradeoffs; see reports/exploration_ipw.json. These are
simulation results, not counterfactual claims about real traffic.

## Local-filesystem registry with champion/candidate pointers, control never canaried

Choice: `adrank/registry.py` registers immutable model versions on the local
filesystem (artifact plus calibration sidecar copied in, metadata JSON with git
SHA, training data window, AUC, normalized entropy, calibration ratio, ONNX
parity diff, calibration curve, and SHA-256 checksums rechecked on resolve).
`pointers.json` names champion, candidate, and previous champion, plus the
deployment state, and is written atomically. Serving loads the champion pointer
when a registry is configured, routes shadow/canary through the existing
controller in `/rank`, persists every deployment transition back to the
registry so rollback survives restart, and picks up a promotion on reload. The
control arm is never shadow-scored or canaried.
Alternative: keep loading `artifacts/server_model.onnx` by path and treat
deployment as process state, or adopt a hosted registry (MLflow server) now.
Why: a version name that can be overwritten, or an artifact that can be edited
in place, makes every offline metric unaccountable; immutability plus checksum
verification is the part of a registry that carries the safety, and it fits in
one module with plain JSON a human can inspect. A hosted registry adds access
control and cross-machine consistency this single-process simulated service
cannot honestly exercise, so those limits are stated instead of simulated.
Keeping control clean costs canary speed: at a 5% target share in
`reports/model_registry.json`, 472 of 9,972 treatment users route to the
candidate (2.36% of all users) while 531 control users who hash into the
bucket are never served it. That halved exposure is the price of an
uncontaminated control arm during rollout, and the bench reports both shares
so nobody reads 5% as 5% of traffic. Shadow through `/rank` kept placements
identical on all 500 bench requests at an added p50 of 0.198 ms; candidate
scoring errors surface as request errors rather than failing open, stated as a
limit. Rollback thresholds stay owned by `adrank/drift.py` calibration bands
with the controller's minimum-sample guard, unchanged from the shadow/canary
decision above.

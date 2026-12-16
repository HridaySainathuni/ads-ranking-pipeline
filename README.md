# Ads Ranking Pipeline

An end-to-end ads ranking system: Spark feature pipelines, click-through rate models, an auction, an ONNX serving layer, a smaller model for on-device ranking, and a simulated A/B test that measures what the new ranker actually changes.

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
| True click probability (ceiling) | 0.838 | 0.801 | 1.02 |

Normalized entropy is log loss divided by the log loss of always predicting the average CTR. Lower is better, and below 1.0 means the model beats the base rate. Calibration is predicted clicks over actual clicks.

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

### Serving and deployment

| | Server model | Mobile model |
| --- | --- | --- |
| Trees, max depth | 200, 6 | 40, 4 |
| ONNX file size | 422 KB | 45 KB |
| Scoring 1 ad, p50 | 7 µs | 5 µs |
| Scoring 20 ads, p50 | 110 µs | 12 µs |
| AUC | 0.806 | 0.801 |
| Max difference from scikit-learn | 6e-4 | 3e-4 |

The full `/rank` request with 20 candidates, including feature lookups and the auction, takes 0.28 ms at p50 and 0.61 ms at p99 inside the service ([reports/serving_benchmark.json](reports/serving_benchmark.json)).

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
    GBDT --> ONNX[ONNX export: server and mobile]
    ONNX --> API[FastAPI /rank]
    Store --> API
    API --> Auction[eCPM auction]
    Auction --> AB[A/B test analysis]
```

Data flow: the simulator writes impression logs and content view logs. Spark builds point-in-time features for training and a snapshot of the latest features for serving. The tree model is exported to ONNX. At request time the service looks up features, scores every candidate, ranks by expected value, and prices each slot.

## Tech stack

- Data and features: PySpark, Parquet
- Models: Spark ML, scikit-learn
- Serving: ONNX Runtime, FastAPI
- Experimentation: NumPy, SciPy
- Tests: pytest, ruff, GitHub Actions

## Project structure

```
adrank/
  world.py          # simulated marketplace: users, ads, bids, and the true click model
  features.py       # Spark feature pipeline with 7-day point-in-time aggregates
  models.py         # Spark ML logistic regression and calibrated gradient-boosted trees
  metrics.py        # AUC, log loss, normalized entropy, calibration
  onnx_export.py    # ONNX export, parity check, latency benchmark
  feature_store.py  # online feature lookups, batch and per-request
  auction.py        # eCPM ranking and generalized second-price pricing
  assignment.py     # deterministic experiment assignment
  serving.py        # FastAPI ranking service
  experiment.py     # simulated A/B test and its analysis
scripts/
  run_pipeline.py       # run every step and write reports/results.json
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

Days 0 to 6 only warm up the 7-day features. Days 7 to 11 train, day 12 calibrates, and day 13 is the test set. The A/B test runs on day 14.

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

## Running locally

1. Spark needs Java 17 or 21. Check with `java -version`.

2. Clone the repo and install dependencies:

   ```bash
   git clone https://github.com/HridaySainathuni/ads-ranking-pipeline.git
   cd ads-ranking-pipeline
   pip install -r requirements.txt
   ```

3. Run the pipeline:

   ```bash
   python scripts/run_pipeline.py --small   # about 30 seconds
   python scripts/run_pipeline.py           # full size, about a minute
   ```

   This writes data to `data/`, models and the feature store to `artifacts/`, and results to `reports/results.json`.

4. Optionally, benchmark the service:

   ```bash
   python scripts/benchmark_serving.py
   ```

## Tests and CI

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
```

The tests cover point-in-time correctness with exact values, auction pricing, assignment balance, the experiment statistics, ONNX parity with scikit-learn, parity between the batch and online feature paths, and the API. GitHub Actions runs lint, tests, and a small pipeline run on every pull request and on pushes to main.

## Limitations

- The marketplace is simulated. The numbers show that the pipeline works and how its parts interact, not how a model would perform on a real platform.
- The A/B lift is large because the control policy has no personalization. A real test would compare two personalized models and expect a much smaller lift.
- Spark runs in local mode here. The feature and training code is written for a cluster but has only run on one machine.

## Next steps

- Add a two-tower retrieval stage so ranking scores a few hundred candidates out of the full ad inventory.
- Add budget pacing so advertisers spend evenly through the day.
- Train with an exploration policy and inverse propensity weighting to correct for the logging policy's bias.

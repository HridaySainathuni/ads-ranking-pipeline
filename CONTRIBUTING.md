# Contributing

## How to work on this repo

1. Open an issue first. Describe the goal, the scope, and the acceptance criteria. State what is out of scope.
2. Work on a branch named after the change, for example add-two-tower-retrieval.
3. Open one pull request per change. Keep it small enough to review in one sitting.
4. Do not merge your own pull request without a review.

## Setup

Spark needs Java 17 or 21. Then install the CPU build of PyTorch and the dependencies:

    pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements-dev.txt

## Running the pipeline

    python scripts/run_pipeline.py --small    # about 30 seconds
    python scripts/run_pipeline.py            # full size, about a minute
    torchrun --standalone --nproc_per_node 2 scripts/train_ddp.py

## Running tests

    python -m pytest -q
    python -m ruff check .

The Spark tests start a local session, so the first run takes a few extra seconds.

## Code standards

- Keep feature logic in adrank/features.py. The offline pipeline and the online store must compute the same values, and tests/test_feature_store.py checks that.
- Add a test for new behaviour before or with the change.
- Pin new dependencies in requirements.txt.
- Write commit messages that say what changed and why.

# mini-recommender-system

A small two-stage recommender system built from scratch as a learning
project: **collaborative-filtering recall** followed by a **PyTorch MLP
CTR ranker**. Runs end-to-end on synthetic data out of the box, and also
supports the [MovieLens 100k](https://grouplens.org/datasets/movielens/100k/)
dataset.

## What this is

Most production recommenders don't score every item for every user —
that's too slow. Instead they run in two stages:

1. **Recall**: cheaply narrow millions of items down to a few hundred
   candidates that are plausibly relevant.
2. **Rank**: run a heavier, more accurate model on just those candidates
   to produce the final ordered list.

This project implements a minimal version of that pipeline so I could
actually build both halves myself instead of just reading about them.

## Architecture

```
                 ┌────────────────────┐
 all items  ───► │  Recall stage      │ ───►  ~100 candidates
                 │  Item-based CF     │
                 │  (cosine sim over  │
                 │  user-item matrix) │
                 └────────────────────┘
                            │
                            ▼
                 ┌────────────────────┐
                 │  Rank stage        │ ───►  top-N final list
                 │  PyTorch MLP CTR   │
                 │  (user/item embed  │
                 │   + MLP → sigmoid) │
                 └────────────────────┘
```

- **Recall** (`src/recall/collaborative_filtering.py`): builds a sparse
  user-item interaction matrix, computes item-item cosine similarity
  (pruned to each item's top-k neighbors to keep it tractable), and
  recommends items similar to what a user has already interacted with.
- **Rank** (`src/rank/mlp_ctr.py`): a `CTRDataset` builds positive/negative
  (user, item, label) samples via negative sampling; `MLPRanker` embeds
  user and item IDs, concatenates them, and runs the result through an MLP
  that outputs a click probability.
- **Pipeline** (`src/pipeline.py`): glues the two stages together — recall
  produces candidates, rank re-scores and re-orders them.

## Current progress

- ✅ **Recall stage** — done. Item-based CF is implemented, tested
  (`tests/test_recall.py`), and evaluated with Recall@K on a held-out
  split.
- 🚧 **Rank stage — in progress.** The MLP model, dataset construction, and
  training loop run end-to-end and the loss decreases, but it's not
  finished: no AUC/GAUC evaluation yet, negative sampling is naive
  (uniform random), there's no early stopping/validation split, and it
  only uses raw ID embeddings (no side features). Concrete TODOs are
  tracked at the bottom of `src/rank/mlp_ctr.py`.
- ⬜ Not started: serving/inference API, feature store, online evaluation.

## How to run

```bash
pip install -r requirements.txt

# 1. Recall stage: train item-based CF, print Recall@K
python -m scripts.train_recall

# 2. Rank stage (WIP): train the MLP CTR model, save a checkpoint
python -m scripts.train_rank

# 3. Full pipeline: recall candidates -> re-rank with the MLP checkpoint
python -m scripts.run_pipeline

# run tests
pytest tests/
```

By default all scripts generate a small synthetic implicit-feedback
dataset (see `src/data.py`) so the whole thing is runnable with no
external downloads. To use real data instead, download
[MovieLens 100k](https://grouplens.org/datasets/movielens/100k/) and place
`u.data` at `data/ml-100k/u.data` — it'll be picked up automatically.

## Dependencies

- Python 3.11
- numpy, pandas, scipy, scikit-learn
- PyTorch
- pytest (for tests)

See `requirements.txt` for versions.

## Project layout

```
src/
  data.py                        # data loading / synthetic data / train-test split
  recall/collaborative_filtering.py   # item-based CF recall
  rank/mlp_ctr.py                # PyTorch MLP CTR ranker (WIP)
  pipeline.py                    # two-stage recall -> rank glue
scripts/
  train_recall.py
  train_rank.py
  run_pipeline.py
tests/
  test_recall.py
  test_rank.py
```

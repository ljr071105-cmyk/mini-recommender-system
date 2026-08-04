"""
Recall stage: item-based collaborative filtering.

Given the (sparse) user-item interaction matrix built from training data,
compute item-item cosine similarity and, for a given user, recommend the
top-N items most similar to the items the user has already interacted with
(excluding items already seen).

This stage is complete and covered by tests (see ``tests/test_recall.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize


@dataclass
class RecallResult:
    item_id: int
    score: float


class ItemCFRecall:
    """Item-based collaborative filtering recall.

    Parameters
    ----------
    top_k_neighbors:
        For every item, only keep this many most-similar neighbor items when
        building the similarity matrix (keeps memory bounded on larger
        catalogs).
    """

    def __init__(self, top_k_neighbors: int = 50):
        self.top_k_neighbors = top_k_neighbors
        self.item_sim: sparse.csr_matrix | None = None
        self.user_items: sparse.csr_matrix | None = None
        self.n_users = 0
        self.n_items = 0

    def fit(self, train_df: pd.DataFrame, n_users: int, n_items: int) -> "ItemCFRecall":
        self.n_users = n_users
        self.n_items = n_items

        rows = train_df["user_id"].to_numpy()
        cols = train_df["item_id"].to_numpy()
        # binarize implicit feedback (rating just used as an existence signal)
        data = np.ones(len(train_df), dtype=np.float32)

        user_item = sparse.csr_matrix(
            (data, (rows, cols)), shape=(n_users, n_items)
        )
        self.user_items = user_item

        # cosine similarity between item columns:
        # normalize columns, then item_sim = A^T A
        item_user = user_item.T.tocsr()
        item_user_norm = normalize(item_user, norm="l2", axis=1)
        sim = item_user_norm @ item_user_norm.T
        sim = sim.tolil()
        sim.setdiag(0)  # an item is not its own neighbor
        sim = sim.tocsr()

        if self.top_k_neighbors is not None:
            sim = self._prune_to_top_k(sim, self.top_k_neighbors)

        self.item_sim = sim
        return self

    @staticmethod
    def _prune_to_top_k(sim: sparse.csr_matrix, k: int) -> sparse.csr_matrix:
        """Keep only the top-k similarity values per row."""
        sim = sim.tocsr()
        pruned = sim.copy()
        for i in range(sim.shape[0]):
            start, end = sim.indptr[i], sim.indptr[i + 1]
            row_data = sim.data[start:end]
            if len(row_data) > k:
                # indices (relative to the row) of the smallest values to zero out
                cutoff_idx = np.argpartition(row_data, len(row_data) - k)[: len(row_data) - k]
                pruned.data[start:end][cutoff_idx] = 0
        pruned.eliminate_zeros()
        return pruned

    def recommend(self, user_id: int, top_n: int = 20) -> list[RecallResult]:
        """Recommend up to ``top_n`` candidate items for ``user_id``."""
        if self.item_sim is None or self.user_items is None:
            raise RuntimeError("call .fit() before .recommend()")

        user_row = self.user_items.getrow(user_id)
        if user_row.nnz == 0:
            return []  # cold-start user, nothing to base recall on

        # score[j] = sum over interacted items i of sim(i, j)
        scores = (user_row @ self.item_sim).toarray().ravel()

        # exclude items already interacted with
        seen_items = user_row.indices
        scores[seen_items] = -np.inf

        if top_n >= len(scores):
            top_idx = np.argsort(-scores)
        else:
            top_idx = np.argpartition(-scores, top_n)[:top_n]
            top_idx = top_idx[np.argsort(-scores[top_idx])]

        results = [
            RecallResult(item_id=int(i), score=float(scores[i]))
            for i in top_idx
            if scores[i] > -np.inf
        ]
        return results

    def evaluate_recall_at_k(self, test_df: pd.DataFrame, k: int = 20) -> float:
        """Recall@K over users present in ``test_df``: fraction of held-out
        interactions that appear in each user's top-K recall list.
        """
        hits, total = 0, 0
        for user_id, group in test_df.groupby("user_id"):
            true_items = set(group["item_id"].tolist())
            recs = {r.item_id for r in self.recommend(user_id, top_n=k)}
            hits += len(true_items & recs)
            total += len(true_items)
        return hits / total if total else 0.0

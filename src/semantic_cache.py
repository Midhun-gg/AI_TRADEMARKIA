from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.settings import (
    BUCKET_TOP_CLUSTERS,
    CACHE_CLUSTER_MIN_WEIGHT,
    CANDIDATE_TOP_CLUSTERS,
    SEMANTIC_THRESHOLD,
)


@dataclass
class CacheEntry:
    query: str
    embedding: np.ndarray
    cluster_probs: np.ndarray
    result: Any


class SemanticCache:
    def __init__(self, threshold: float = SEMANTIC_THRESHOLD) -> None:
        self.threshold = threshold
        self.entries: dict[int, CacheEntry] = {}
        self.cluster_buckets: dict[int, set[int]] = {}
        self._next_id = 0

        self.hit_count = 0
        self.miss_count = 0

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    @staticmethod
    def _cluster_similarity(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    def _candidate_ids(self, cluster_probs: np.ndarray) -> set[int]:
        top_clusters = np.argsort(cluster_probs)[-CANDIDATE_TOP_CLUSTERS:][::-1]
        candidate_ids: set[int] = set()
        for c in top_clusters:
            candidate_ids.update(self.cluster_buckets.get(int(c), set()))
        if not candidate_ids:
            candidate_ids = set(self.entries.keys())
        return candidate_ids

    def _combined_score(self, embedding_a: np.ndarray, clusters_a: np.ndarray, entry: CacheEntry) -> float:
        semantic = self._cosine(embedding_a, entry.embedding)
        cluster = self._cluster_similarity(clusters_a, entry.cluster_probs)
        # Combined metric helps reject semantically close but cluster-inconsistent queries.
        return 0.75 * semantic + 0.25 * cluster

    def lookup(self, query_embedding: np.ndarray, query_cluster_probs: np.ndarray) -> tuple[CacheEntry | None, float]:
        best_entry = None
        best_score = -1.0
        for entry_id in self._candidate_ids(query_cluster_probs):
            entry = self.entries[entry_id]
            score = self._combined_score(query_embedding, query_cluster_probs, entry)
            if score > best_score:
                best_score = score
                best_entry = entry
        if best_entry is not None and best_score >= self.threshold:
            self.hit_count += 1
            return best_entry, best_score
        self.miss_count += 1
        return None, best_score

    def insert(self, query: str, query_embedding: np.ndarray, query_cluster_probs: np.ndarray, result: Any) -> None:
        entry_id = self._next_id
        self._next_id += 1
        entry = CacheEntry(
            query=query,
            embedding=query_embedding.copy(),
            cluster_probs=query_cluster_probs.copy(),
            result=result,
        )
        self.entries[entry_id] = entry
        top_clusters = np.argsort(query_cluster_probs)[-BUCKET_TOP_CLUSTERS:][::-1]
        for c in top_clusters:
            c = int(c)
            if float(query_cluster_probs[c]) < CACHE_CLUSTER_MIN_WEIGHT:
                continue
            self.cluster_buckets.setdefault(c, set()).add(entry_id)

    def clear(self) -> None:
        self.entries.clear()
        self.cluster_buckets.clear()
        self._next_id = 0
        self.hit_count = 0
        self.miss_count = 0

    def stats(self) -> dict[str, float | int]:
        total_requests = self.hit_count + self.miss_count
        hit_rate = float(self.hit_count / total_requests) if total_requests else 0.0
        return {
            "total_entries": len(self.entries),
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": round(hit_rate, 6),
        }


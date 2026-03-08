from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chromadb
import joblib
import numpy as np
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from src.settings import ARTIFACT_DIR, CHROMA_DIR, EMBEDDING_MODEL_NAME, RETRIEVAL_SNIPPET_CHARS, RETRIEVAL_TOP_K


class SearchService:
    def __init__(self) -> None:
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_collection("newsgroups")
        self.gmm = joblib.load(ARTIFACT_DIR / "gmm_model.joblib")
        self.pca = joblib.load(ARTIFACT_DIR / "pca_model.joblib")
        self.manifest = json.loads((ARTIFACT_DIR / "manifest.json").read_text(encoding="utf-8"))

    def embed_query(self, query: str) -> np.ndarray:
        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]
        return embedding.astype(np.float32)

    def cluster_distribution(self, embedding: np.ndarray) -> np.ndarray:
        reduced = self.pca.transform(embedding.reshape(1, -1))
        probs = self.gmm.predict_proba(reduced)[0]
        return probs.astype(np.float32)

    def _query_collection(self, embedding: np.ndarray, cluster_id: int, top_k: int = RETRIEVAL_TOP_K) -> list[dict[str, Any]]:
        response = self.collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=top_k,
            where={"dominant_cluster": int(cluster_id)},
            include=["documents", "distances", "metadatas"],
        )
        rows: list[dict[str, Any]] = []
        docs = response.get("documents", [[]])[0]
        dists = response.get("distances", [[]])[0]
        metas = response.get("metadatas", [[]])[0]
        for i, doc in enumerate(docs):
            rows.append(
                {
                    "document": doc,
                    "distance": float(dists[i]),
                    "metadata": metas[i] if i < len(metas) else {},
                }
            )
        return rows

    def compute_result(self, query: str, embedding: np.ndarray, cluster_probs: np.ndarray) -> dict[str, Any]:
        top_clusters = np.argsort(cluster_probs)[-3:][::-1]
        candidates: list[dict[str, Any]] = []
        for cluster_id in top_clusters:
            candidates.extend(self._query_collection(embedding, int(cluster_id), top_k=RETRIEVAL_TOP_K))
        candidates.sort(key=lambda x: x["distance"])
        unique: list[dict[str, Any]] = []
        seen = set()
        for row in candidates:
            key = row["document"][:120]
            if key in seen:
                continue
            seen.add(key)
            unique.append(row)
            if len(unique) >= RETRIEVAL_TOP_K:
                break
        snippets = [
            u["document"][:RETRIEVAL_SNIPPET_CHARS].replace("\n", " ").strip()
            for u in unique
        ]
        return {
            "summary": " || ".join(snippets),
            "top_docs": unique,
        }


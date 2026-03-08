from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import chromadb
import joblib
import numpy as np
from chromadb.config import Settings
from sklearn.datasets import fetch_20newsgroups
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sentence_transformers import SentenceTransformer

from src.settings import (
    ARTIFACT_DIR,
    CHROMA_DIR,
    CLUSTER_REPORT_PATH,
    EMBEDDING_MODEL_NAME,
    EMBED_BATCH_SIZE,
    GMM_MAX_ITER,
    MAX_CLUSTERS,
    MIN_CLUSTERS,
    PCA_COMPONENTS,
)


def _clean_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _load_dataset() -> tuple[list[str], list[str], list[int]]:
    # We drop headers/footers/quoted replies to reduce author signatures,
    # email routing metadata, and duplicated quote chains that dominate semantics.
    data = fetch_20newsgroups(
        subset="all",
        remove=("headers", "footers", "quotes"),
    )
    texts = [_clean_text(t) for t in data.data]
    labels = [data.target_names[i] for i in data.target]
    label_ids = data.target.tolist()
    return texts, labels, label_ids


def _embed_texts(texts: list[str], model: SentenceTransformer) -> np.ndarray:
    vectors = model.encode(
        texts,
        batch_size=EMBED_BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return vectors.astype(np.float32)


def _choose_cluster_count(x_reduced: np.ndarray) -> tuple[int, dict[int, float]]:
    bic_scores: dict[int, float] = {}
    best_k = MIN_CLUSTERS
    best_bic = np.inf
    for k in range(MIN_CLUSTERS, MAX_CLUSTERS + 1):
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            max_iter=GMM_MAX_ITER,
            random_state=42,
            reg_covar=1e-6,
        )
        gmm.fit(x_reduced)
        bic = gmm.bic(x_reduced)
        bic_scores[k] = float(bic)
        if bic < best_bic:
            best_bic = bic
            best_k = k
    return best_k, bic_scores


def _fit_soft_clusters(embeddings: np.ndarray) -> tuple[GaussianMixture, PCA, np.ndarray, dict[int, float]]:
    pca = PCA(n_components=PCA_COMPONENTS, random_state=42)
    reduced = pca.fit_transform(embeddings)
    best_k, bic_scores = _choose_cluster_count(reduced)
    gmm = GaussianMixture(
        n_components=best_k,
        covariance_type="diag",
        max_iter=GMM_MAX_ITER,
        random_state=42,
        reg_covar=1e-6,
    )
    gmm.fit(reduced)
    probs = gmm.predict_proba(reduced).astype(np.float32)
    return gmm, pca, probs, bic_scores


def _persist_chroma(texts: list[str], labels: list[str], embeddings: np.ndarray, cluster_probs: np.ndarray) -> None:
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    try:
        client.delete_collection("newsgroups")
    except Exception:
        pass
    collection = client.create_collection(
        "newsgroups",
        metadata={"hnsw:space": "cosine"},
    )

    batch = 500
    for i in range(0, len(texts), batch):
        j = min(i + batch, len(texts))
        ids = [str(x) for x in range(i, j)]
        docs = texts[i:j]
        embs = embeddings[i:j].tolist()
        dom_clusters = cluster_probs[i:j].argmax(axis=1)
        probs = cluster_probs[i:j]
        metas = []
        for offset, dom in enumerate(dom_clusters):
            row = probs[offset]
            top_idx = np.argsort(row)[-3:][::-1]
            metas.append(
                {
                    "label": labels[i + offset],
                    "dominant_cluster": int(dom),
                    "cluster_1": int(top_idx[0]),
                    "cluster_1_prob": float(row[top_idx[0]]),
                    "cluster_2": int(top_idx[1]),
                    "cluster_2_prob": float(row[top_idx[1]]),
                    "cluster_3": int(top_idx[2]),
                    "cluster_3_prob": float(row[top_idx[2]]),
                }
            )
        collection.add(ids=ids, documents=docs, embeddings=embs, metadatas=metas)


def _write_cluster_report(
    texts: list[str],
    labels: list[str],
    cluster_probs: np.ndarray,
    bic_scores: dict[int, float],
) -> None:
    dominant = cluster_probs.argmax(axis=1)
    k = int(cluster_probs.shape[1])
    lines: list[str] = []
    lines.append("# Cluster Analysis")
    lines.append("")
    lines.append("## Cluster count selection (BIC)")
    lines.append("")
    lines.append("| k | BIC |")
    lines.append("|---|-----|")
    for key, value in sorted(bic_scores.items(), key=lambda x: x[0]):
        lines.append(f"| {key} | {value:,.2f} |")
    lines.append("")
    lines.append(f"Chosen cluster count: **{k}**")
    lines.append("")
    lines.append("## Cluster summaries")
    lines.append("")

    for cluster_id in range(k):
        idx = np.where(dominant == cluster_id)[0]
        if len(idx) == 0:
            continue
        cluster_labels = [labels[i] for i in idx]
        values, counts = np.unique(cluster_labels, return_counts=True)
        top_pairs = sorted(zip(values.tolist(), counts.tolist()), key=lambda x: x[1], reverse=True)[:5]
        lines.append(f"### Cluster {cluster_id}")
        lines.append(f"- Documents: {len(idx)}")
        lines.append("- Top source labels: " + ", ".join([f"{name} ({count})" for name, count in top_pairs]))
        high_conf = idx[np.argsort(cluster_probs[idx, cluster_id])[::-1][:3]]
        low_conf = idx[np.argsort(cluster_probs[idx, cluster_id])[:3]]
        lines.append("- High-confidence examples:")
        for doc_idx in high_conf:
            snippet = texts[doc_idx][:180].replace("\n", " ")
            lines.append(f"  - #{doc_idx}: {snippet}")
        lines.append("- Boundary/uncertain examples:")
        boundary_sorted = idx[np.argsort(np.max(cluster_probs[idx], axis=1))[:3]]
        for doc_idx in boundary_sorted:
            snippet = texts[doc_idx][:180].replace("\n", " ")
            top2 = np.argsort(cluster_probs[doc_idx])[-2:][::-1]
            lines.append(
                f"  - #{doc_idx}: p(c{top2[0]})={cluster_probs[doc_idx, top2[0]]:.3f}, "
                f"p(c{top2[1]})={cluster_probs[doc_idx, top2[1]]:.3f} | {snippet}"
            )
        lines.append("")

    CLUSTER_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def build_artifacts(force_rebuild: bool = False) -> dict[str, Any]:
    manifest_path = ARTIFACT_DIR / "manifest.json"
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    if manifest_path.exists() and not force_rebuild:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    texts, labels, label_ids = _load_dataset()
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = _embed_texts(texts, model)
    gmm, pca, cluster_probs, bic_scores = _fit_soft_clusters(embeddings)

    np.save(ARTIFACT_DIR / "embeddings.npy", embeddings)
    np.save(ARTIFACT_DIR / "cluster_probs.npy", cluster_probs)
    np.save(ARTIFACT_DIR / "label_ids.npy", np.asarray(label_ids, dtype=np.int32))
    (ARTIFACT_DIR / "texts.json").write_text(json.dumps(texts), encoding="utf-8")
    (ARTIFACT_DIR / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    joblib.dump(gmm, ARTIFACT_DIR / "gmm_model.joblib")
    joblib.dump(pca, ARTIFACT_DIR / "pca_model.joblib")

    _persist_chroma(texts, labels, embeddings, cluster_probs)
    _write_cluster_report(texts, labels, cluster_probs, bic_scores)

    manifest = {
        "embedding_model": EMBEDDING_MODEL_NAME,
        "total_docs": len(texts),
        "embedding_dim": int(embeddings.shape[1]),
        "n_clusters": int(cluster_probs.shape[1]),
        "bic_scores": bic_scores,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


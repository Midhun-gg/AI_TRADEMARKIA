from __future__ import annotations

import random

from src.pipeline import build_artifacts
from src.search_service import SearchService
from src.semantic_cache import SemanticCache


def run(threshold: float, queries: list[str], paraphrases: list[str]) -> dict[str, float]:
    cache = SemanticCache(threshold=threshold)
    search = SearchService()

    for q in queries:
        emb = search.embed_query(q)
        probs = search.cluster_distribution(emb)
        hit, _ = cache.lookup(emb, probs)
        if hit is None:
            result = search.compute_result(q, emb, probs)
            cache.insert(q, emb, probs, result)

    for q in paraphrases:
        emb = search.embed_query(q)
        probs = search.cluster_distribution(emb)
        hit, _ = cache.lookup(emb, probs)
        if hit is None:
            result = search.compute_result(q, emb, probs)
            cache.insert(q, emb, probs, result)

    stats = cache.stats()
    return {
        "threshold": threshold,
        "hit_rate": stats["hit_rate"],
        "hits": stats["hit_count"],
        "misses": stats["miss_count"],
        "entries": stats["total_entries"],
    }


if __name__ == "__main__":
    build_artifacts(force_rebuild=False)
    base_queries = [
        "space shuttle propulsion failures",
        "graphics card drivers and rendering bugs",
        "middle east peace negotiation updates",
        "windows file system recovery tools",
        "motorcycle maintenance for beginners",
        "atheism and moral philosophy arguments",
        "firearm policy debate in the US",
        "hockey playoff predictions this season",
        "x11 display manager troubleshooting",
        "encryption key exchange explanation",
    ]
    paraphrases = [
        "issues in space shuttle engine systems",
        "GPU driver problems causing bad graphics",
        "recent talks about peace in the middle east",
        "how to recover files on windows",
        "starter tips for maintaining a bike motorcycle",
        "arguments about morality without religion",
        "discussion around gun laws in america",
        "forecast for this year's hockey playoffs",
        "troubleshoot X11 display startup problems",
        "how public key exchange works in cryptography",
    ]
    random.seed(42)
    random.shuffle(base_queries)
    random.shuffle(paraphrases)
    for threshold in [0.75, 0.80, 0.84, 0.88, 0.92]:
        print(run(threshold, base_queries, paraphrases))


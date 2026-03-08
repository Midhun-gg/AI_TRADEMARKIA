from __future__ import annotations

from contextlib import asynccontextmanager
from threading import Thread

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.pipeline import build_artifacts
from src.search_service import SearchService
from src.semantic_cache import SemanticCache


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=4000)


class QueryResponse(BaseModel):
    query: str
    cache_hit: bool
    matched_query: str | None
    similarity_score: float
    result: str
    dominant_cluster: int


class CacheStatsResponse(BaseModel):
    total_entries: int
    hit_count: int
    miss_count: int
    hit_rate: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.cache = SemanticCache()
    app.state.search = None
    app.state.init_ready = False
    app.state.init_error = None
    def _init_models() -> None:
        try:
            build_artifacts(force_rebuild=False)
            app.state.search = SearchService()
            app.state.init_ready = True
        except Exception as exc:  # pragma: no cover
            app.state.init_error = str(exc)

    Thread(target=_init_models, daemon=True).start()
    yield


app = FastAPI(
    title="Semantic Cache API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    if app.state.init_error:
        return {"status": "error", "detail": app.state.init_error}
    if app.state.init_ready:
        return {"status": "ready"}
    return {"status": "initializing"}


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest) -> QueryResponse:
    query_text = payload.query.strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if app.state.init_error:
        raise HTTPException(status_code=500, detail=f"Initialization failed: {app.state.init_error}")
    if not app.state.init_ready or app.state.search is None:
        raise HTTPException(status_code=503, detail="Service initializing. Retry in a few seconds.")

    search: SearchService = app.state.search
    cache: SemanticCache = app.state.cache

    query_embedding = search.embed_query(query_text)
    cluster_probs = search.cluster_distribution(query_embedding)
    dominant_cluster = int(cluster_probs.argmax())

    cached_entry, score = cache.lookup(query_embedding, cluster_probs)
    if cached_entry is not None:
        return QueryResponse(
            query=query_text,
            cache_hit=True,
            matched_query=cached_entry.query,
            similarity_score=round(score, 4),
            result=cached_entry.result["summary"],
            dominant_cluster=dominant_cluster,
        )

    result = search.compute_result(query_text, query_embedding, cluster_probs)
    cache.insert(
        query=query_text,
        query_embedding=query_embedding,
        query_cluster_probs=cluster_probs,
        result=result,
    )
    return QueryResponse(
        query=query_text,
        cache_hit=False,
        matched_query=None,
        similarity_score=round(max(score, 0.0), 4),
        result=result["summary"],
        dominant_cluster=dominant_cluster,
    )


@app.get("/cache/stats", response_model=CacheStatsResponse)
def cache_stats() -> CacheStatsResponse:
    cache: SemanticCache = app.state.cache
    return CacheStatsResponse(**cache.stats())


@app.delete("/cache")
def clear_cache() -> dict[str, str]:
    cache: SemanticCache = app.state.cache
    cache.clear()
    return {"status": "cache cleared"}

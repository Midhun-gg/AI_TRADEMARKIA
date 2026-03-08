# Trademarkia AI&ML Engineer Task

Lightweight semantic search system over the 20 Newsgroups dataset with:
- vector embeddings + persistent vector database
- fuzzy clustering (soft assignments)
- semantic cache built from first principles
- FastAPI service with live cache state management

## 1) Setup (venv)

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Shortcut:

```powershell
.\scripts\setup_venv.ps1
```

## 2) Run API (single command)

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 3) Docker run

```powershell
docker build -t fastapi-semantic-cache .
docker run --rm -p 8000:8000 fastapi-semantic-cache
```

Notes:
- `requirements.txt` pins CPU-only torch to avoid downloading CUDA runtime wheels.
- First startup can take time because artifacts are built/downloaded.

## 4) Required API verification steps

Use a new terminal while the server is running.

1. Check readiness:

```powershell
curl.exe http://127.0.0.1:8000/health
```

- `{"status":"initializing"}` => wait and retry.
- `{"status":"ready"}` => proceed.
- `{"status":"error","detail":"..."}` => inspect logs.

2. Cache stats endpoint:

```powershell
curl.exe http://127.0.0.1:8000/cache/stats
```

3. Query endpoint:

```powershell
$body = @{ query = "fix X11 display startup issue on linux" } | ConvertTo-Json
Invoke-RestMethod -Method POST -Uri "http://127.0.0.1:8000/query" -ContentType "application/json" -Body $body
```

4. Stats after query:

```powershell
Invoke-RestMethod -Method GET -Uri "http://127.0.0.1:8000/cache/stats"
```

5. Flush cache:

```powershell
Invoke-RestMethod -Method DELETE -Uri "http://127.0.0.1:8000/cache"
Invoke-RestMethod -Method GET -Uri "http://127.0.0.1:8000/cache/stats"
```

## 5) Endpoint contract

### POST `/query`
Request:

```json
{ "query": "how do i fix x11 display issues on linux" }
```

Response:

```json
{
  "query": "...",
  "cache_hit": true,
  "matched_query": "...",
  "similarity_score": 0.91,
  "result": "...",
  "dominant_cluster": 3
}
```

### GET `/cache/stats`

```json
{
  "total_entries": 42,
  "hit_count": 17,
  "miss_count": 25,
  "hit_rate": 0.405
}
```

### DELETE `/cache`
Clears cache and resets all stats.

## 6) Design notes (by assignment part)

### Part 1: Embedding + vector DB
- Removes headers/footers/quotes to reduce metadata leakage and quote-chain noise.
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (quality/latency tradeoff).
- Vector database: persistent ChromaDB (`artifacts/chroma_db`).

### Part 2: Fuzzy clustering
- Uses `GaussianMixture` posterior probabilities for soft membership.
- Chooses cluster count by BIC over `k=8..30`.
- Generates analysis report at `artifacts/cluster_report.md`.

### Part 3: Semantic cache
- No Redis/Memcached/caching libraries.
- Cache lookup uses:
  - embedding similarity
  - cluster-profile similarity
  - cluster-bucket candidate pruning
- Main tunable parameter: `SEMANTIC_THRESHOLD` in `src/settings.py`.

### Part 4: FastAPI state management
- Startup initializes cache immediately and performs heavy model/artifact setup in background.
- `/query` returns `503` while initializing, then serves normal responses when ready.
- `/cache/stats` and `/cache` expose cache runtime state.

## 7) Useful scripts

```powershell
python .\scripts\build_artifacts.py
python .\scripts\evaluate_cache_threshold.py
```

## 8) Submission checklist

- GitHub repository link
- Live project/API link
- Access granted to `recruitments@trademarkia.com`

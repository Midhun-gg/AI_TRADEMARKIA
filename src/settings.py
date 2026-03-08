from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT_DIR / "artifacts"
CHROMA_DIR = ARTIFACT_DIR / "chroma_db"
CLUSTER_REPORT_PATH = ARTIFACT_DIR / "cluster_report.md"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_BATCH_SIZE = 256

# Cluster search space. We choose the final value via BIC on reduced embeddings.
MIN_CLUSTERS = 8
MAX_CLUSTERS = 30
PCA_COMPONENTS = 64
GMM_MAX_ITER = 200

# Retrieval controls
RETRIEVAL_TOP_K = 5
RETRIEVAL_SNIPPET_CHARS = 260

# Semantic cache controls
SEMANTIC_THRESHOLD = 0.84
CANDIDATE_TOP_CLUSTERS = 3
BUCKET_TOP_CLUSTERS = 3
CACHE_CLUSTER_MIN_WEIGHT = 0.08


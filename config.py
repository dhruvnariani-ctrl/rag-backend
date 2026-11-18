import os

from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _csv(name: str, default: str) -> tuple[str, ...]:
    raw = os.getenv(name, default)
    return tuple(
        item.strip()
        for item in raw.split(",")
        if item.strip()
    )


# Qdrant Cloud
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = os.getenv(
    "QDRANT_COLLECTION",
    "rag_e5_large_v2_v2",
)
# Image collection (CLIP). Text chunks point to images via image_assets.
IMAGES_COLLECTION = os.getenv(
    "IMAGES_COLLECTION",
    "rag_images_clip_v1",
)

# Embedding model — keep compatible with the existing indexed vectors
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "intfloat/e5-large-v2",
)
MODEL_NAME = EMBEDDING_MODEL
VECTOR_SIZE = 1024


# Generation provider
GENERATION_PROVIDER = os.getenv(
    "GENERATION_PROVIDER",
    "cohere",
).lower()

COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")
COHERE_MODEL = os.getenv(
    "COHERE_MODEL",
    "command-a-03-2025",
)

if GENERATION_PROVIDER not in ("cohere", "qwen"):
    raise ValueError(
        "GENERATION_PROVIDER must be cohere or qwen"
    )

if GENERATION_PROVIDER == "cohere" and not COHERE_API_KEY:
    raise ValueError(
        "COHERE_API_KEY is missing in .env"
    )

# Local generation model (llama.cpp)
LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL",
    "http://127.0.0.1:8080/v1",
)
LLM_API_KEY = os.getenv("LLM_API_KEY", "local-model")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3-4b")

GENERATION_MAX_TOKENS = int(
    os.getenv("GENERATION_MAX_TOKENS", "4096")
)
GENERATION_TEMPERATURE = float(
    os.getenv("GENERATION_TEMPERATURE", "0.1")
)
GENERATION_DISABLE_THINKING = (
    os.getenv("GENERATION_DISABLE_THINKING", "true").lower()
    == "true"
)
GENERATION_RETRY_INCOMPLETE = (
    os.getenv("GENERATION_RETRY_INCOMPLETE", "false").lower()
    == "true"
)

# Retrieval
TOP_K = int(os.getenv("TOP_K", "8"))

# Relationship expansion — read-only Qdrant operations
RELATIONSHIP_EXPANSION_ENABLED = (
    os.getenv("RELATIONSHIP_EXPANSION_ENABLED", "true").lower()
    == "true"
)
SCROLL_PAGE_SIZE = int(os.getenv("SCROLL_PAGE_SIZE", "256"))

# ------------------------------------------------------------
# Generic retrieval / orchestration settings
# ------------------------------------------------------------

# Payload field that identifies the document a chunk belongs to.
# Every relationship scope is keyed by (document, field, value).
DOCUMENT_ID_FIELD = os.getenv("DOCUMENT_ID_FIELD", "doc_key")

# How an explicit document restriction is applied to vector search:
#   server - Qdrant payload filter (needs a keyword index on the field)
#   client - over-fetch, then filter in Python
#   auto   - try server, fall back to client with a logged warning
DOCUMENT_FILTER_MODE = os.getenv("DOCUMENT_FILTER_MODE", "auto").lower()

# Candidate grouping fields are discovered from the data. A payload
# field is a candidate when its name matches one of these glob
# patterns. Nothing here names a specific document type.
GROUP_FIELD_PATTERNS = _csv(
    "GROUP_FIELD_PATTERNS",
    "*_id,group_uid,section",
)
# Fields that identify a single chunk and must never act as groups.
GROUP_FIELD_EXCLUDE = _csv(
    "GROUP_FIELD_EXCLUDE",
    "chunk_id,source_chunk_id,doc_id,point_id,qdrant_point_id",
)
# A value must be shared by at least this many chunks to form a group.
GROUP_MIN_SIZE = int(os.getenv("GROUP_MIN_SIZE", "2"))

# Fields that give chunks a natural order inside a document.
ORDERING_FIELD_PATTERNS = _csv(
    "ORDERING_FIELD_PATTERNS",
    "sheet,row,*_row,page,page_number,cell,slot_number,"
    "*_index,*_order,*_seq,locator",
)

# Payload fields that link a text chunk to images in IMAGES_COLLECTION.
IMAGE_LINK_FIELDS = _csv(
    "IMAGE_LINK_FIELDS",
    "image_assets,image_refs",
)

# Semantic retrieval
RETRIEVAL_LIMIT = int(os.getenv("RETRIEVAL_LIMIT", "40"))
# 0 disables the threshold. Set it only after evaluation.
RETRIEVAL_SCORE_THRESHOLD = float(
    os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0")
)

# Relationship expansion limits
EXPANSION_MAX_DEPTH = int(os.getenv("EXPANSION_MAX_DEPTH", "2"))
EXPANSION_MAX_RECORDS = int(os.getenv("EXPANSION_MAX_RECORDS", "250"))
EXPANSION_MAX_GROUP_SIZE = int(
    os.getenv("EXPANSION_MAX_GROUP_SIZE", "200")
)

# Token budget (llama.cpp server context size must match -c)
LLM_CONTEXT_TOKENS = int(os.getenv("LLM_CONTEXT_TOKENS", "8192"))
PROMPT_OVERHEAD_TOKENS = int(os.getenv("PROMPT_OVERHEAD_TOKENS", "8000"))
CONTEXT_TOKEN_BUDGET = int(
    os.getenv(
        "CONTEXT_TOKEN_BUDGET",
        str(
            LLM_CONTEXT_TOKENS
            - GENERATION_MAX_TOKENS
            - PROMPT_OVERHEAD_TOKENS
        ),
    )
)

LOG_TIMINGS = os.getenv("LOG_TIMINGS", "true").lower() == "true"

# Orchestration
PRUNE_METADATA = os.getenv("PRUNE_METADATA", "true").lower() == "true"
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "600"))
# Configuration validation
if not QDRANT_URL:
    raise ValueError("QDRANT_URL is missing in .env")
if not QDRANT_API_KEY:
    raise ValueError("QDRANT_API_KEY is missing in .env")
if not QDRANT_COLLECTION:
    raise ValueError("QDRANT_COLLECTION is missing in .env")
if not EMBEDDING_MODEL:
    raise ValueError("EMBEDDING_MODEL is missing in .env")
if not LLM_BASE_URL:
    raise ValueError("LLM_BASE_URL is missing in .env")
if not LLM_API_KEY:
    raise ValueError("LLM_API_KEY is missing in .env")
if not LLM_MODEL:
    raise ValueError("LLM_MODEL is missing in .env")
if GENERATION_MAX_TOKENS < 1:
    raise ValueError("GENERATION_MAX_TOKENS must be positive")
if not 0 <= GENERATION_TEMPERATURE <= 2:
    raise ValueError("GENERATION_TEMPERATURE must be between 0 and 2")
if TOP_K < 1:
    raise ValueError("TOP_K must be positive")
if SCROLL_PAGE_SIZE < 1:
    raise ValueError("SCROLL_PAGE_SIZE must be positive")
if DOCUMENT_FILTER_MODE not in ("server", "client", "auto"):
    raise ValueError("DOCUMENT_FILTER_MODE must be server, client or auto")
if GROUP_MIN_SIZE < 2:
    raise ValueError("GROUP_MIN_SIZE must be at least 2")
if RETRIEVAL_LIMIT < 1:
    raise ValueError("RETRIEVAL_LIMIT must be positive")
if not 0 <= RETRIEVAL_SCORE_THRESHOLD <= 1:
    raise ValueError("RETRIEVAL_SCORE_THRESHOLD must be between 0 and 1")
if EXPANSION_MAX_DEPTH < 0:
    raise ValueError("EXPANSION_MAX_DEPTH cannot be negative")
if EXPANSION_MAX_RECORDS < 1:
    raise ValueError("EXPANSION_MAX_RECORDS must be positive")
if EXPANSION_MAX_GROUP_SIZE < 1:
    raise ValueError("EXPANSION_MAX_GROUP_SIZE must be positive")
if CONTEXT_TOKEN_BUDGET < 500:
    raise ValueError(
        "CONTEXT_TOKEN_BUDGET is below 500 tokens; "
        "raise LLM_CONTEXT_TOKENS or lower GENERATION_MAX_TOKENS."
    )

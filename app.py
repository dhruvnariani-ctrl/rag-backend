
from contextlib import asynccontextmanager
from time import perf_counter
import base64
import logging

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

from config import (
    EMBEDDING_MODEL,
    LLM_MODEL,
    QDRANT_COLLECTION,
    QDRANT_URL,
    QDRANT_API_KEY,
    IMAGES_COLLECTION,
    SCROLL_PAGE_SIZE,
)

from models import (
    QueryRequest,
    QueryResponse,
    AskResponse,
)

from retriever import Retriever
from generator import Generator
from context_pipeline import ContextPipeline


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.retriever = None
    app.state.generator = None
    app.state.context_pipeline = None
    app.state.image_client = None

    retriever = None
    generator = None
    image_client = None

    try:
        retriever = Retriever()

        # Read-only snapshot of existing Qdrant payloads.
        all_records = retriever.load_context_records()

        generator = Generator()

        # Dedicated client for retrieving stored image payloads.
        image_client = QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            timeout=30,
        )

        app.state.retriever = retriever
        app.state.generator = generator
        app.state.context_pipeline = ContextPipeline(all_records)
        app.state.image_client = image_client

        print(
            "Context pipeline initialized with",
            len(all_records),
            "records.",
        )

        yield

    finally:
        if retriever is not None:
            retriever.close()

        if generator is not None:
            generator.close()

        if image_client is not None:
            image_client.close()


app = FastAPI(
    title="Technical Documents RAG API",
    description=(
        "Relationship-aware technical document RAG "
        "using Qdrant, E5 and local Qwen."
    ),
    version="2.3.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# CORS
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Existing Answer API router
# --------------------------------------------------

from answer_api import router as answer_router

app.include_router(answer_router)

# --------------------------------------------------
# Existing Answer API router TESTING FOR NEW FEATURES
# --------------------------------------------------

from answer_v2_api import router as answer_v2_router
app.include_router(answer_v2_router)
# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health():
    retriever = getattr(app.state, "retriever", None)
    generator = getattr(app.state, "generator", None)
    context_pipeline = getattr(
        app.state,
        "context_pipeline",
        None,
    )
    image_client = getattr(
        app.state,
        "image_client",
        None,
    )

    return {
        "status": "ok",
        "embedding_model": EMBEDDING_MODEL,
        "generation_model": LLM_MODEL,
        "qdrant_collection": QDRANT_COLLECTION,
        "retriever_loaded": retriever is not None,
        "generator_loaded": generator is not None,
        "context_pipeline_loaded": context_pipeline is not None,
        "image_client_loaded": image_client is not None,
        "indexed_points": (
            retriever.point_count
            if retriever is not None
            else 0
        ),
    }


# --------------------------------------------------
# Image serving endpoint
# --------------------------------------------------


@app.get("/images/{asset_id}")
def serve_image(asset_id: str):
    image_client = getattr(app.state, "image_client", None)

    if image_client is None:
        raise HTTPException(
            status_code=503,
            detail="Image client has not loaded.",
        )

    if not asset_id or len(asset_id) > 128:
        raise HTTPException(
            status_code=400,
            detail="Invalid image asset ID.",
        )

    try:
        # The image collection is small (13 assets).
        # Scan it directly instead of relying on a Qdrant payload filter.
        matching_payloads = []
        offset = None

        while True:
            points, offset = image_client.scroll(
                collection_name=IMAGES_COLLECTION,
                limit=SCROLL_PAGE_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for point in points:
                payload = point.payload or {}

                if str(payload.get("asset_id") or "") == asset_id:
                    matching_payloads.append(payload)

            if offset is None:
                break

        if len(matching_payloads) != 1:
            logger.warning(
                "Image lookup: asset_id=%s, matches=%s",
                asset_id,
                len(matching_payloads),
            )

            raise HTTPException(
                status_code=404,
                detail="Image not found or asset ID is ambiguous.",
            )

        payload = matching_payloads[0]

        # Reject assets explicitly excluded from retrieval.
        link_status = str(
            payload.get("link_status") or ""
        ).lower()

        asset_role = str(
            payload.get("asset_role") or ""
        ).lower()

        if (
            link_status.startswith("excluded_from_retrieval")
            or "header logo" in asset_role
            or "transparent placeholder" in asset_role
            or payload.get("is_tiny_or_placeholder_candidate") is True
        ):
            raise HTTPException(
                status_code=404,
                detail="Image is excluded from retrieval.",
            )

        encoded = payload.get("b64")

        if not encoded:
            raise HTTPException(
                status_code=404,
                detail="Image data is unavailable.",
            )

        # Support ordinary Base64 and data-URI Base64.
        if isinstance(encoded, bytes):
            encoded = encoded.decode("ascii")

        if isinstance(encoded, str) and encoded.startswith("data:"):
            encoded = encoded.split(",", 1)[1]

        try:
            image_bytes = base64.b64decode(
                encoded,
                validate=True,
            )
        except Exception:
            logger.exception(
                "Base64 decoding failed for %s",
                asset_id,
            )

            raise HTTPException(
                status_code=500,
                detail="Stored image data is invalid.",
            )

        if not image_bytes:
            raise HTTPException(
                status_code=500,
                detail="Decoded image is empty.",
            )

        mime = str(
            payload.get("mime")
            or payload.get("media_type")
            or "image/png"
        ).lower()

        supported_mime_types = {
            "image/png",
            "image/jpeg",
            "image/webp",
        }

        if mime not in supported_mime_types:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported image format: {mime}",
            )

        logger.info(
            "Image served: asset_id=%s, bytes=%s, mime=%s",
            asset_id,
            len(image_bytes),
            mime,
        )

        return Response(
            content=image_bytes,
            media_type=mime,
            headers={
                "Cache-Control": "private, max-age=3600",
                "X-Content-Type-Options": "nosniff",
            },
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception(
            "Image serving failed for asset %s",
            asset_id,
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve image.",
        )

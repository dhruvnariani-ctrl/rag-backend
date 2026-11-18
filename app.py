
from contextlib import asynccontextmanager
import base64
import logging
import os

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware

from qdrant_client import QdrantClient

from config import (
    QDRANT_URL,
    QDRANT_API_KEY,
    IMAGES_COLLECTION,
    SCROLL_PAGE_SIZE,
)


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.image_client = None
    app.state.orchestrator_v2 = None

    image_client = None

    try:
        # Dedicated read client for stored image payloads.
        image_client = QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            timeout=30,
        )
        app.state.image_client = image_client

        yield

    finally:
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

_default_frontend_origins = "http://localhost:5173,http://127.0.0.1:5173"
FRONTEND_ORIGINS = [
    origin.strip()
    for origin in os.getenv("FRONTEND_ORIGINS", _default_frontend_origins).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Existing Answer API router
# --------------------------------------------------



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
    image_client = getattr(app.state, "image_client", None)
    v2_engine = getattr(app.state, "orchestrator_v2", None)

    return {
        "status": "ok",
        "answer_api": "v2",
        "v2_engine_loaded": v2_engine is not None,
        "image_client_loaded": image_client is not None,
        "images_collection": IMAGES_COLLECTION,
    }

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

# RAG Backend — Render Deployment

## Architecture

- Render hosts the FastAPI backend.
- Cohere provides V2 text embeddings and primary answer generation.
- Qdrant Cloud stores the existing text and image collections.
- The existing Qwen fallback code is preserved. No separate Qwen server or tunnel is configured for Render.

## Existing Qdrant collections

The backend uses these existing collections:

- Text: `rag_cohere_embed_v5_1024`
- Images: `rag_images_clip_v1`

The legacy configuration value `QDRANT_COLLECTION` remains available for compatibility.

Do not recreate, migrate, overwrite, or re-embed either collection. Existing indexed data, including the 13 CLIP image records, must remain unchanged.

## GitHub deployment

1. Review the changes on `feature/pc-model-service`.
2. Run the test suite.
3. Stage and commit the approved deployment files.
4. Merge the feature branch into `main`.
5. Push `main` to GitHub.

## Render configuration

Connect the GitHub repository to Render and create a Web Service.

**Root directory:** repository root

**Build command:**

```bash
pip install -r requirements.txt
```

**Start command:**

```bash
uvicorn app:app --host 0.0.0.0 --port $PORT
```

### Environment variables

Configure these in the Render dashboard. Use your actual secret values there, not in GitHub.

**Qdrant**
- `QDRANT_URL`
- `QDRANT_API_KEY`
- `QDRANT_COLLECTION=rag_e5_large_v2_v2`
- `IMAGES_COLLECTION=rag_images_clip_v1`

**Cohere and V2 retrieval**
- `GENERATION_PROVIDER=cohere`
- `COHERE_API_KEY`
- `COHERE_MODEL=command-a-03-2025`
- `V2_TEXT_COLLECTION=rag_cohere_embed_v5_1024`
- `V2_COHERE_EMBED_MODEL=embed-v5.0-pro`

**Existing application configuration**
- `EMBEDDING_MODEL=intfloat/e5-large-v2`
- `LLM_BASE_URL=http://127.0.0.1:8080/v1`
- `LLM_API_KEY=local-model`
- `LLM_MODEL=qwen3-4b`
- `LLM_CONTEXT_TOKENS=16384`
- `PROMPT_OVERHEAD_TOKENS=1000`
- `GENERATION_MAX_TOKENS=4096`
- `GENERATION_TEMPERATURE=0.1`
- `FRONTEND_ORIGINS` set to the actual frontend URL

Also configure any other required application settings using the tested values in your local environment. Do not upload your `.env` file to GitHub.

The existing generator tries Cohere first and then attempts its configured Qwen fallback if Cohere fails. On Render, the configured localhost address refers to the Render container. If Qwen is unavailable there, the fallback attempt fails and the request returns an error. This is acceptable; no separate model infrastructure is part of this deployment.

## Deployment verification

After Render deploys:

1. Open `/health` and verify the backend responds.
2. Submit a V2 text query.
3. Test an image-linked query.
4. Verify that the backend can access both existing Qdrant collections.
5. Confirm that the frontend can reach the Render backend.

The deployment must not change existing Qdrant collection contents or point counts.

## Scope

This deployment includes the FastAPI backend only. Frontend deployment is configured separately.

No PC model service, Cloudflare Tunnel, VPC, E5 hosting, or separate reranker infrastructure is required for this deployment.

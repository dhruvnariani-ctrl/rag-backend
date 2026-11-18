import os
from qdrant_client import QdrantClient

url = os.getenv("QDRANT_URL")
api_key = os.getenv("QDRANT_API_KEY")

if not url or not api_key:
    raise RuntimeError(
        "QDRANT_URL or QDRANT_API_KEY missing. "
        "Check your .env file."
    )

client = QdrantClient(url=url, api_key=api_key, timeout=30)

print("\n========== QDRANT COLLECTIONS ==========")

collections = client.get_collections().collections

for c in collections:
    print("-", c.name)

print("\n========== SELECT COLLECTION ==========")

# Automatically inspect all collections.
for collection in collections:
    name = collection.name
    print(f"\n\n========== COLLECTION: {name} ==========")

    info = client.get_collection(name)

    print("Points count:", info.points_count)
    print("Indexed vectors count:", info.indexed_vectors_count)
    print("Vector configuration:", info.config.params.vectors)

    points, next_offset = client.scroll(
        collection_name=name,
        limit=3,
        with_payload=True,
        with_vectors=True
    )

    print("Sample points retrieved:", len(points))

    for i, point in enumerate(points, 1):
        payload = point.payload or {}

        print(f"\n--- POINT {i} ---")
        print("ID:", point.id)
        print("Payload fields:", list(payload.keys()))

        print("Text available:", bool(payload.get("text")))
        print("Embedding text available:",
              bool(payload.get("embedding_text")))

        print("Relationships:",
              len(payload.get("relationships") or []))

        print("Metadata available:",
              bool(payload.get("metadata")))

        print("Embedding model:",
              payload.get("embedding_model"))

        print("Vector available:", point.vector is not None)

    print("\nNext offset available:", next_offset is not None)

print("\n========== DIAGNOSTIC COMPLETE ==========")

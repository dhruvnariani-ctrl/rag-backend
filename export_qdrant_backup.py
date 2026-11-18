import os
import json
from pathlib import Path
from datetime import datetime, timezone
from qdrant_client import QdrantClient

url = os.getenv("QDRANT_URL")
api_key = os.getenv("QDRANT_API_KEY")

if not url or not api_key:
    raise RuntimeError("Qdrant credentials are missing.")

client = QdrantClient(url=url, api_key=api_key, timeout=60)

OUTPUT = Path("qdrant_recovery_backup")
OUTPUT.mkdir(parents=True, exist_ok=True)

COLLECTIONS = [
    "rag_e5_large_v2_v2",
    "rag_images_clip_v1",
]

def json_default(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    raise TypeError(f"Cannot serialize {type(obj)}")

manifest = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "collections": {}
}

for collection in COLLECTIONS:
    print(f"\nExporting: {collection}")

    info = client.get_collection(collection)
    output_file = OUTPUT / f"{collection}.jsonl"

    count = 0
    offset = None

    with output_file.open("w", encoding="utf-8") as f:
        while True:
            points, next_offset = client.scroll(
                collection_name=collection,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=True
            )

            for point in points:
                record = {
                    "id": str(point.id),
                    "payload": point.payload,
                    "vector": point.vector
                }

                f.write(json.dumps(
                    record,
                    ensure_ascii=False,
                    default=json_default
                ) + "\n")

                count += 1

            print(f"  Exported: {count}", end="\r")

            if next_offset is None:
                break

            offset = next_offset

    manifest["collections"][collection] = {
        "expected_points": info.points_count,
        "exported_points": count,
        "file": output_file.name,
        "bytes": output_file.stat().st_size
    }

    print(f"\n  Completed: {count} points")
    print(f"  File size: {output_file.stat().st_size:,} bytes")

manifest_file = OUTPUT / "backup_manifest.json"
manifest_file.write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)

print("\n========== BACKUP SUMMARY ==========")

for name, details in manifest["collections"].items():
    print(name)
    print("Expected:", details["expected_points"])
    print("Exported:", details["exported_points"])

    if details["expected_points"] != details["exported_points"]:
        print("WARNING: Point count mismatch!")

print("\nBackup directory:", OUTPUT.resolve())
print("Backup manifest:", manifest_file.resolve())
print("\nBACKUP EXPORT FINISHED")


import json
from pathlib import Path
from collections import Counter

BACKUP = Path("qdrant_recovery_backup")
SOURCE = BACKUP / "rag_e5_large_v2_v2.jsonl"
OUTPUT = BACKUP / "recovered_normalizedchunk_candidate.jsonl"
REPORT = BACKUP / "recovery_validation.json"

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

seen_ids = set()
doc_counts = Counter()
type_counts = Counter()

missing = Counter()
relationship_count = 0
records = 0
duplicates = []
errors = []

required_fields = [
    "id",
    "doc_key",
    "text",
    "embedding_text",
    "chunk_type",
]

with SOURCE.open("r", encoding="utf-8") as src, \
     OUTPUT.open("w", encoding="utf-8") as out:

    for line_number, line in enumerate(src, 1):
        try:
            record = json.loads(line)
            payload = record["payload"]

            records += 1

            chunk_id = payload.get("chunk_id") or payload.get("id")

            if chunk_id in seen_ids:
                duplicates.append(str(chunk_id))

            seen_ids.add(chunk_id)

            for field in required_fields:
                if not payload.get(field):
                    missing[field] += 1

            doc_counts[payload.get("doc_key", "UNKNOWN")] += 1
            type_counts[payload.get("chunk_type", "UNKNOWN")] += 1

            relationship_count += len(
                payload.get("relationships") or []
            )

            # Preserve the complete original payload.
            out.write(
                json.dumps(payload, ensure_ascii=False) + "\n"
            )

        except Exception as exc:
            errors.append({
                "line": line_number,
                "error": str(exc)
            })

report = {
    "source": str(SOURCE),
    "candidate": str(OUTPUT),
    "records_read": records,
    "unique_chunk_ids": len(seen_ids),
    "duplicate_chunk_ids": duplicates,
    "missing_fields": dict(missing),
    "document_counts": dict(doc_counts),
    "chunk_type_counts": dict(type_counts),
    "total_relationships": relationship_count,
    "errors": errors,
    "candidate_bytes": OUTPUT.stat().st_size,
}

REPORT.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n========== RECOVERY VALIDATION ==========")
print(json.dumps(report, indent=2, ensure_ascii=False))
print("\nCandidate:", OUTPUT.resolve())
print("Report:", REPORT.resolve())

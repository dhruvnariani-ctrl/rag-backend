"""Removes restated metadata from chunk text before it reaches the model.

Some chunk text carries the chunk's own relationship records as JSON,
and identifier lines that repeat payload fields. Those lines add tokens
without adding facts. Only these lines are removed:

1. Relationship JSON: a block that opens with { or [ under a key that is
   one of the chunk's own relationship keys, or under a label that names
   a relationship or an edge (whole words, so "Knowledge" or "Ledger"
   does not qualify), through its matching close; and a single quoted
   "key": value line whose key is a relationship key.
2. Identifier lines: "Label ID: value" where value equals an identifier
   already present in the chunk's payload.

Everything else is kept. Removed lines are returned for audit.
No document type or field name is referenced.
"""

from __future__ import annotations

import re

_OPENS = re.compile(r"[\[{]\s*$")
_KEY = re.compile(r'^\s*"?([A-Za-z_][\w ]*?)"?\s*:')
_ID_LINE = re.compile(
    r"^\s*[A-Za-z][\w ]*?\s+ID\s*:\s*(\S+)\s*$",
    re.IGNORECASE,
)
_STRUCTURE_ONLY = re.compile(r"^[\]\[{}(),\s]+$")

# Words of a label: handles snake_case, camelCase and ALL CAPS.
_WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")
_EDGE_WORDS = frozenset({"edge", "edges"})


def _raw_label(line: str) -> str:
    match = _KEY.match(line)

    return match.group(1).strip() if match else ""


def _label(line: str) -> str:
    return _raw_label(line).lower()


def _is_relationship_label(raw: str) -> bool:
    """Does the label name a relationship or an edge?

    "relationship" is matched anywhere (no ordinary word contains it).
    "edge" must be a whole word: "Knowledge", "Pledge" and "Ledger"
    contain the letters but are not edges.
    """

    if "relationship" in raw.lower():
        return True

    return any(word.lower() in _EDGE_WORDS for word in _WORDS.findall(raw))


def _opens_relationship_block(line: str, edge_keys: set[str]) -> bool:
    raw = _raw_label(line)
    label = raw.lower()

    return bool(
        label
        and (label in edge_keys or _is_relationship_label(raw))
    )


def prune_lines(
    lines: list[str],
    edge_keys: set[str],
    id_values: set[str],
) -> tuple[list[str], list[str]]:
    """Return (kept, removed). Lines are kept in their original order."""

    kept: list[str] = []
    removed: list[str] = []
    index = 0

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if _OPENS.search(stripped) and _opens_relationship_block(
            line, edge_keys
        ):
            end, depth = index, 0

            while end < len(lines):
                depth += lines[end].count("[") + lines[end].count("{")
                depth -= lines[end].count("]") + lines[end].count("}")

                if depth <= 0:
                    break

                end += 1

            if end < len(lines) and depth <= 0:
                removed.extend(lines[index:end + 1])
                index = end + 1
                continue

        if stripped.startswith('"') and _label(line) in edge_keys:
            removed.append(line)
        elif _STRUCTURE_ONLY.match(stripped):
            removed.append(line)
        else:
            match = _ID_LINE.match(line)

            if match and match.group(1) in id_values:
                removed.append(line)
            else:
                kept.append(line)

        index += 1

    return kept, removed

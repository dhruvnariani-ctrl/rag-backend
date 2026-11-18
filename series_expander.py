"""V2-only: continued-table series.

A table that runs over several pages is stored as several tables, each
repeating the same header row. Nothing in the payload links them, so
group expansion stops at one table and the steps of a procedure that
spans three tables arrive as three unrelated fragments.

This module reads the already-stored chunks (nothing is re-ingested,
nothing in Qdrant changes) and learns, per document:

* a SERIES: two or more consecutive tables whose header rows are
  identical. "Header row" is found from the chunk text itself (every
  cell of the row repeats its own column label), not from a document
  name or a field name;
* RUNS inside a series: a new run starts at a heading that shares
  words with the document title ("Peel Test Process" does, "Machine
  Start-up" does not). When no heading matches, the series is one run.

It then does two things, for /answer_v2 only:

1. apply_series(): after graph.expand, a series that holds a seed is
   replaced by its content rows in document order (only the runs that
   hold a seed). Header-row chunks of a series are left out of the
   evidence in every mode.
2. run_label(): the assembler prints one label line per run, so a row
   that never names its procedure ("Set the tensile speed...") is shown
   under the procedure it belongs to.

3. select_runs(): when the caller promoted seeds (see apply_series) and
   they fall in two or more runs, keep the run that matches the
   question's distinguishing terms and drop the others.

Nothing here touches /answer. Set SERIES_EXPANSION_ENABLED=false to
turn the whole feature off (read when the series index is built).
"""

from __future__ import annotations

import os
import re
import weakref
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any

from relationship_graph import Expansion, RelationshipGraph, ResolvedGroup

SERIES_FIELD = "continued_series"
SERIES_LABEL = SERIES_FIELD + "="
ENV_FLAG = "SERIES_EXPANSION_ENABLED"

_COLUMN = re.compile(r"^Column\s+\d+\s+\((.*)$")
_HEADING = re.compile(r"^\s*([^:\n]{2,60}?)\s*:\s*-")
_WORD = re.compile(r"[a-z0-9]+")


def enabled() -> bool:
    return os.getenv(ENV_FLAG, "true").strip().lower() not in (
        "0", "false", "no", "off",
    )


# ============================================================
# Reading a table row from its chunk text
# ============================================================

def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def _tokens(text: str) -> set[str]:
    return {
        word[:-1] if len(word) > 3 and word.endswith("s") else word
        for word in _WORD.findall(text.lower())
    }


def _cells(lines) -> list[str]:
    """The text after 'Column N (' of every cell line, in order."""

    cells: list[str] = []

    for line in lines:
        match = _COLUMN.match(line)

        if match:
            cells.append(match.group(1))

    return cells


def _header_label(cell: str) -> str | None:
    """'<label>): <label>' means the cell repeats its own column label."""

    size = len(cell) - 3

    if size <= 0 or size % 2:
        return None

    half = size // 2

    if cell[half:half + 3] == "): " and cell[:half] == cell[half + 3:]:
        return cell[:half].strip()

    return None


def header_columns(lines) -> tuple[str, ...] | None:
    """Column labels when the chunk is a header row, else None."""

    cells = _cells(lines)

    if not cells:
        return None

    labels = [_header_label(cell) for cell in cells]

    if any(label is None for label in labels):
        return None

    return tuple(labels)  # type: ignore[arg-type]


def _heading(lines) -> str | None:
    """'Name:-' at the start of a row's first cell."""

    cells = _cells(lines)

    if not cells:
        return None

    _label, sep, value = cells[0].partition("): ")

    if not sep:
        return None

    match = _HEADING.match(value)

    return match.group(1).strip() if match else None


def _title_match(heading: str, title: str | None) -> bool:
    if not title:
        return False

    wanted = _tokens(heading)
    shared = len(wanted & _tokens(title))

    return shared >= 2 or (shared >= 1 and shared == len(wanted))


def _document_title(doc: Any, ids: list[str]) -> str | None:
    for chunk_id in ids:
        for line in doc.lines.get(chunk_id, ()):
            if line.lower().startswith("document:"):
                title = line.split(":", 1)[1].strip()

                if title:
                    return title

    return None


# ============================================================
# Index
# ============================================================

@dataclass(frozen=True)
class Run:
    series: str
    index: int
    title: str | None
    label: str
    chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class Series:
    id: str
    document: str
    field: str
    tables: tuple[str, ...]
    columns: tuple[str, ...]
    header_ids: tuple[str, ...]
    runs: tuple[Run, ...]

    @property
    def content_ids(self) -> tuple[str, ...]:
        return tuple(c for run in self.runs for c in run.chunk_ids)

    @property
    def member_ids(self) -> frozenset[str]:
        return frozenset(self.header_ids) | frozenset(self.content_ids)


@dataclass
class SeriesIndex:
    series: list[Series] = field(default_factory=list)
    run_of: dict[tuple[str, str], Run] = field(default_factory=dict)
    header_run: dict[tuple[str, str], Run] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return not self.series

    def is_header(self, document: str, chunk_id: str) -> bool:
        return (document, chunk_id) in self.header_run

    def run_for(self, document: str, chunk_id: str) -> Run | None:
        key = (document, chunk_id)

        return self.run_of.get(key) or self.header_run.get(key)


def _label(title: str | None, columns: tuple[str, ...]) -> str:
    cols = " | ".join(columns)
    head = f"Procedure: {title}" if title else "Continued table"

    return f"{head} (table rows in document order; columns: {cols})"


def _split_runs(
    series_id: str,
    doc: Any,
    content: list[str],
    title: str | None,
    columns: tuple[str, ...],
) -> tuple[Run, ...]:
    starts: list[tuple[int, str | None]] = []

    for position, chunk_id in enumerate(content):
        heading = _heading(doc.lines.get(chunk_id, ()))

        if heading and _title_match(heading, title):
            starts.append((position, heading))

    if not starts or starts[0][0] != 0:
        starts.insert(0, (0, None))

    runs: list[Run] = []

    for number, (begin, name) in enumerate(starts):
        end = starts[number + 1][0] if number + 1 < len(starts) else len(content)
        runs.append(
            Run(
                series=series_id,
                index=number,
                title=name,
                label=_label(name, columns),
                chunk_ids=tuple(content[begin:end]),
            )
        )

    return tuple(runs)


def _tables(doc: Any, name: str) -> list[dict[str, Any]]:
    """Tables of one group field that start with a header row."""

    found: list[dict[str, Any]] = []

    for value, members in doc.groups[name].items():
        if len(members) >= len(doc.ids):
            continue

        positions = [doc.order[m] for m in members]
        first = positions[0]

        # a table is one unbroken stretch of the document
        if positions != list(range(first, first + len(members))):
            continue

        headers = []
        content = []
        columns = None

        for member in members:
            labels = header_columns(doc.lines.get(member, ()))

            if labels is not None and not content:
                headers.append(member)
                columns = columns or labels
            else:
                content.append(member)

        if headers and content and columns:
            found.append(
                {
                    "value": value,
                    "first": first,
                    "last": positions[-1],
                    "columns": columns,
                    "headers": headers,
                    "content": content,
                }
            )

    return sorted(found, key=lambda t: t["first"])


def _series_of_doc(document: str, doc: Any) -> list[Series]:
    result: list[Series] = []
    claimed: set[str] = set()

    for name in sorted(doc.groups, key=lambda n: -doc.depth.get(n, 0)):
        chain: list[dict[str, Any]] = []

        def close() -> None:
            if len(chain) >= 2:
                columns = chain[0]["columns"]
                content = [c for t in chain for c in t["content"]]
                headers = [h for t in chain for h in t["headers"]]
                sid = f"{chain[0]['value']}..{chain[-1]['value']}"
                title = _document_title(doc, content)

                result.append(
                    Series(
                        id=sid,
                        document=document,
                        field=name,
                        tables=tuple(t["value"] for t in chain),
                        columns=columns,
                        header_ids=tuple(headers),
                        runs=_split_runs(sid, doc, content, title, columns),
                    )
                )
                claimed.update(headers)
                claimed.update(content)

            chain.clear()

        for table in _tables(doc, name):
            members = set(table["headers"]) | set(table["content"])

            if members & claimed:
                close()
                continue

            if chain and (
                _norm(" ".join(chain[-1]["columns"]))
                != _norm(" ".join(table["columns"]))
                or chain[-1]["last"] + 1 != table["first"]
            ):
                close()

            chain.append(table)

        close()

    return result


def build_index(graph: Any) -> SeriesIndex:
    index = SeriesIndex()
    docs = getattr(graph, "_docs", None)

    if not enabled() or not isinstance(docs, dict):
        return index

    for document in sorted(docs):
        doc = docs[document]

        for series in _series_of_doc(document, doc):
            index.series.append(series)

            for run in series.runs:
                for chunk_id in run.chunk_ids:
                    index.run_of[(document, chunk_id)] = run

            for header in series.header_ids:
                # the run of the first content row that follows it
                position = doc.order[header]
                follower = next(
                    (
                        c for c in series.content_ids
                        if doc.order[c] > position
                    ),
                    None,
                )
                run = index.run_of.get((document, follower))

                if run is not None:
                    index.header_run[(document, header)] = run

    return index


_CACHE: "weakref.WeakKeyDictionary[Any, SeriesIndex]" = (
    weakref.WeakKeyDictionary()
)


def get_index(graph: Any) -> SeriesIndex:
    """Series index of a graph, built once per graph object."""

    try:
        cached = _CACHE.get(graph)
    except TypeError:
        return build_index(graph)

    if cached is None:
        cached = build_index(graph)
        _CACHE[graph] = cached

    return cached


def run_label(graph: Any, document: str, chunk_id: str) -> str | None:
    run = get_index(graph).run_of.get((document, chunk_id))

    return run.label if run else None


# ============================================================
# Expansion
# ============================================================

def _refresh(result: Expansion, graph: Any, documents: dict[str, str]) -> None:
    ordered: list[str] = []
    seen: set[str] = set()

    def add(chunk_id: str, document: str) -> None:
        if chunk_id not in seen:
            seen.add(chunk_id)
            ordered.append(chunk_id)
            documents[chunk_id] = document

    for group in result.groups:
        for chunk_id in group.chunk_ids:
            add(chunk_id, group.document)

    for chunk_id in result.standalone_ids:
        add(chunk_id, documents[chunk_id])

    for chunk_id in result.linked_ids:
        add(chunk_id, documents[chunk_id])

    result.chunk_ids = ordered
    result.chunk_documents = {c: documents[c] for c in ordered}
    result.flags = {}

    for chunk_id in ordered:
        found = graph._docs[documents[chunk_id]].flags.get(chunk_id)

        if found:
            result.flags[chunk_id] = sorted(found)

    seed_chunks = {
        c for g in result.groups for c in g.seed_ids
    } | set(result.standalone_ids)

    result.stats = dict(result.stats)
    result.stats.update(
        {
            "groups": len(result.groups),
            "chunks": len(ordered),
            "seed_chunks": len(seed_chunks & seen),
            "expansion_added": len(ordered) - len(seed_chunks & seen),
        }
    )


def apply_series(
    expansion: Expansion,
    graph: Any,
    analysis: Any = None,
    promoted: Any = (),
) -> Expansion:
    """Series-aware version of an Expansion. Returns a new object.

    Header-row chunks of a series are always removed. In group and
    complete mode, a series that holds a seed becomes one group: the
    content rows of the runs that hold a seed, in document order.
    Seeds-only mode is not widened, except for `promoted` chunk ids
    (seeds the reranker placed first that the dense order had left out):
    those widen to their own run even in seeds-only mode.
    """

    if expansion is None:
        return expansion

    index = get_index(graph)

    if index.empty:
        return expansion

    documents = dict(expansion.chunk_documents)

    groups = [replace(g) for g in expansion.groups]
    standalone = list(expansion.standalone_ids)
    linked = list(expansion.linked_ids)
    alternatives = [dict(a) for a in expansion.alternatives]
    warnings = list(expansion.warnings)
    touched: list[dict[str, Any]] = []

    # seeds that sit in a series, taken before any header is removed
    anchors: list[tuple[str, str]] = []

    for group in groups:
        for chunk_id in group.seed_ids:
            anchors.append((group.document, chunk_id))

    for chunk_id in standalone:
        anchors.append((documents[chunk_id], chunk_id))

    widen = expansion.mode != "seeds"
    promoted_set = {str(p) for p in (promoted or ())}
    max_size = int(getattr(graph.settings, "max_group_size", 200))

    for series in index.series:
        members = series.member_ids
        present = any(
            c in members
            for c in (
                [c for g in groups if g.document == series.document
                 for c in g.chunk_ids]
                + standalone + linked
            )
        )

        if not present:
            continue

        runs: list[Run] = []
        seeds: list[str] = []
        usable = anchors if widen else [
            a for a in anchors if a[1] in promoted_set
        ]

        for document, chunk_id in usable:
            if document != series.document or chunk_id not in members:
                continue

            run = index.run_for(document, chunk_id)

            if run is None:
                continue

            if run not in runs:
                runs.append(run)

            if chunk_id in series.header_ids:
                chunk_id = run.chunk_ids[0]

            if chunk_id not in seeds:
                seeds.append(chunk_id)

        info = {
            "series": series.id,
            "document": series.document,
            "header_chunks_removed": 0,
            "widened": False,
        }

        # ---- drop the header rows from every list ----
        for group in groups:
            if group.document != series.document:
                continue

            kept = [c for c in group.chunk_ids if c not in series.header_ids]
            info["header_chunks_removed"] += len(group.chunk_ids) - len(kept)
            group.chunk_ids = kept

        before = len(standalone) + len(linked)
        standalone = [
            c for c in standalone
            if not (documents[c] == series.document and c in series.header_ids)
        ]
        linked = [
            c for c in linked
            if not (documents[c] == series.document and c in series.header_ids)
        ]
        info["header_chunks_removed"] += before - len(standalone) - len(linked)

        if (widen or promoted_set) and runs:
            ordered_runs = [r for r in series.runs if r in runs]
            chunk_ids = [c for r in ordered_runs for c in r.chunk_ids]
            truncated = False

            if len(chunk_ids) > max_size:
                chunk_ids = RelationshipGraph._window(chunk_ids, seeds, max_size)
                truncated = True
                warnings.append(
                    f"group_truncated_size_limit:{series.document}:"
                    f"{SERIES_FIELD}={series.id}"
                )

            inside: list[int] = []
            others: set[str] = set()

            for position, group in enumerate(groups):
                if group.document != series.document:
                    continue

                if group.chunk_ids and set(group.chunk_ids) <= set(
                    series.content_ids
                ):
                    inside.append(position)
                else:
                    others |= set(group.chunk_ids)

            for position in inside:
                for chunk_id in groups[position].seed_ids:
                    if chunk_id in series.content_ids and chunk_id not in seeds:
                        seeds.append(chunk_id)

            # An alternative whose rows are already in an included run
            # is the same procedure, not a competing group. One that
            # belongs to a run left out stays an alternative, so the
            # ambiguity check still sees the competition.
            doc = graph._docs[series.document]
            included = set(chunk_ids)
            kept_alt = []

            for alt in alternatives:
                alt_members = set(
                    doc.groups.get(alt.get("field"), {}).get(
                        str(alt.get("value")), ()
                    )
                ) - set(series.header_ids)

                if (
                    alt.get("document") == series.document
                    and alt_members
                    and alt_members <= included
                ):
                    for chunk_id in alt.get("seed_ids", []):
                        if chunk_id in series.content_ids and chunk_id not in seeds:
                            seeds.append(chunk_id)
                else:
                    kept_alt.append(alt)

            alternatives = kept_alt

            at = inside[0] if inside else len(groups)
            groups = [g for i, g in enumerate(groups) if i not in inside]

            if not set(chunk_ids) <= others:
                new = ResolvedGroup(
                    document=series.document,
                    field=SERIES_FIELD,
                    value=series.id,
                    chunk_ids=list(chunk_ids),
                    seed_ids=[s for s in seeds if s in chunk_ids],
                    reason="continued_series_runs",
                    whole_document=False,
                    truncated=truncated,
                    path=[],
                    shared_lines=[
                        r.title or "Continued table" for r in ordered_runs
                    ],
                )
                groups.insert(at, new)

                for chunk_id in chunk_ids:
                    documents[chunk_id] = series.document

                standalone = [
                    c for c in standalone
                    if not (documents[c] == series.document and c in chunk_ids)
                ]
                info["widened"] = True
                info["runs"] = [r.title or "Continued table" for r in ordered_runs]
                info["chunks"] = len(chunk_ids)

        touched.append(info)

    groups = [g for g in groups if g.chunk_ids]

    result = replace(
        expansion,
        groups=groups,
        standalone_ids=standalone,
        linked_ids=linked,
        alternatives=alternatives,
        warnings=warnings,
        chunk_documents=dict(expansion.chunk_documents),
    )

    _refresh(result, graph, documents)
    result.stats["series"] = touched

    return result


# ============================================================
# Run selection
# ============================================================

def _counts(lines) -> Counter:
    counter: Counter = Counter()

    for line in lines:
        for word in _WORD.findall(str(line).lower()):
            counter[
                word[:-1] if len(word) > 3 and word.endswith("s") else word
            ] += 1

    return counter


def select_runs(
    expansion: Expansion,
    graph: Any,
    analysis: Any = None,
    promoted: Any = (),
) -> Expansion:
    """Keep the run of promoted seeds that the question is about.

    Applies only when seeds were promoted and they sit in two or more
    runs. Every run is scored on the question's keywords: a term found in
    the run's title counts double, and a term found in the rows counts by
    its share of all candidate runs, so a word common to every run (for
    example "test") adds the same to each and decides nothing. The best
    run must win by RUN_SELECT_MARGIN (default 0.5); otherwise every run
    stays. Only chunks that were added by series widening are dropped:
    seeds and standalone chunks of the original expansion are kept.
    Skipped for compare, summary and complete-mode questions.
    """

    promoted_ids = [str(p) for p in (promoted or ())]

    if expansion is None or not promoted_ids:
        return expansion

    if expansion.mode == "complete" or getattr(analysis, "intent", "") in (
        "compare", "summary",
    ):
        return expansion

    terms: set[str] = set()

    for keyword in getattr(analysis, "keywords", None) or []:
        terms |= _tokens(str(keyword))

    index = get_index(graph)

    if not terms or index.empty:
        return expansion

    pairs: list[tuple[str, Run]] = []

    for chunk_id in promoted_ids:
        document = expansion.chunk_documents.get(chunk_id)
        run = index.run_of.get((document, chunk_id)) if document else None

        if run is not None and all(run != r for _d, r in pairs):
            pairs.append((document, run))

    if len(pairs) < 2:
        return expansion

    title_words: list[set[str]] = []
    rows: list[Counter] = []

    for document, run in pairs:
        doc = graph._docs[document]
        title_words.append(_tokens(run.title or ""))
        rows.append(
            _counts(
                line
                for chunk_id in run.chunk_ids
                for line in doc.lines.get(chunk_id, ())
            )
        )

    scores = [0.0] * len(pairs)

    for term in terms:
        total = sum(row[term] for row in rows)

        for number in range(len(pairs)):
            if term in title_words[number]:
                scores[number] += 2.0

            if total:
                scores[number] += rows[number][term] / total

    order = sorted(range(len(pairs)), key=lambda n: -scores[n])
    margin = float(os.getenv("RUN_SELECT_MARGIN", "0.5"))

    if scores[order[0]] - scores[order[1]] < margin:
        return expansion

    winner = pairs[order[0]][1]
    losers = [run for _d, run in pairs if run != winner]
    promoted_set = set(promoted_ids)

    protected = {
        s for g in expansion.groups for s in g.seed_ids if s not in promoted_set
    } | set(expansion.standalone_ids) | set(winner.chunk_ids)
    drop = {c for run in losers for c in run.chunk_ids} - protected

    if not drop:
        return expansion

    groups = []

    for group in expansion.groups:
        if group.field == SERIES_FIELD:
            group = replace(
                group,
                chunk_ids=[c for c in group.chunk_ids if c not in drop],
                seed_ids=[c for c in group.seed_ids if c not in drop],
            )

        if group.chunk_ids:
            groups.append(group)

    result = replace(expansion, groups=groups)
    _refresh(result, graph, dict(expansion.chunk_documents))
    result.stats["run_selection"] = {
        "kept": winner.title or winner.label,
        "dropped": [run.title or run.label for run in losers],
        "scores": [round(score, 3) for score in scores],
    }

    return result

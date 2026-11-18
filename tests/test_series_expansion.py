"""Continued-table series: retrieval for /answer_v2 only.

The peel work instruction stores one procedure over three tables
(table_001..003) and a second one over three more (table_004..006),
each table repeating the same header row, with nothing linking them.
These tests use the real stored chunks (peel_chunks.json) and small
synthetic documents. No Qdrant, no model.
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from context_assembler import (  # noqa: E402
    ContextAssembler,
    TokenCounter,
    _build_sections,
)
from context_assembler_v2 import ContextAssemblerV2  # noqa: E402
from query_analyzer import analyze_query  # noqa: E402
from relationship_graph import ExpansionSettings, RelationshipGraph  # noqa: E402
from series_expander import (  # noqa: E402
    SERIES_FIELD,
    apply_series,
    get_index,
    header_columns,
)

RECORDS = json.loads((ROOT / "peel_chunks.json").read_text(encoding="utf-8"))
SHORT = {record["chunk_id"][-4:]: record["chunk_id"] for record in RECORDS}

PEEL_RUN = ["0004", "0006", "0008"]
LAP_RUN = ["0010", "0012", "0014"]
HEADERS = ["0003", "0005", "0007", "0009", "0011", "0013"]


def _graph():
    return RelationshipGraph(RECORDS)


def _short(ids):
    return [chunk_id[-4:] for chunk_id in ids]


def _expand(graph, question, numbers):
    analysis = analyze_query(question)
    seeds = [
        {"chunk_id": SHORT[n], "score": 1.0 - 0.05 * i}
        for i, n in enumerate(numbers)
    ]
    base = graph.expand(seeds, analysis)

    return analysis, base, apply_series(base, graph, analysis)


def _context(graph, expansion, analysis):
    assembler = ContextAssemblerV2(graph, TokenCounter("estimate"), 5000)

    return assembler.assemble_v2(expansion, analysis)


def _procedure_of(context, chunk_id):
    """The run label a chunk is shown under (block, section or row)."""

    for block in context.blocks:
        for section in block.sections:
            for member in section.members:
                if member.chunk_id == chunk_id:
                    lines = block.header + section.header + member.lines
                    labels = [x for x in lines if x.startswith(
                        ("Procedure:", "Continued table"))]
                    return labels[0] if labels else None

    return None


# ------------------------------------------------------------
# Detection on the real chunks
# ------------------------------------------------------------

def test_peel_series_runs_and_headers():
    index = get_index(_graph())

    assert len(index.series) == 1
    series = index.series[0]
    assert series.tables == tuple(f"table_00{i}" for i in range(1, 7))
    assert _short(series.header_ids) == HEADERS
    assert [r.title for r in series.runs] == [
        "Peel Test Process", "Lap Shear Strength Test",
    ]
    assert [_short(r.chunk_ids) for r in series.runs] == [PEEL_RUN, LAP_RUN]


def test_machine_start_up_does_not_start_a_run():
    # same bold list item style as the two test names, but it shares no
    # words with the document title
    runs = get_index(_graph()).series[0].runs

    assert "Machine Start-up" not in [r.title for r in runs]
    assert SHORT["0006"] in runs[0].chunk_ids


def test_other_tables_are_not_a_series():
    index = get_index(_graph())
    outside = ["0001", "0002", "0015", "0016", "0017"] + [
        f"{n:04d}" for n in range(18, 26)
    ]

    for number in outside:
        assert index.run_for("peel", SHORT[number]) is None


def test_header_row_needs_every_cell_to_repeat_its_label():
    assert header_columns(
        ["Column 0 (A): A", "Column 1 (B): B"]
    ) == ("A", "B")
    assert header_columns(["Column 0 (A): A", "Column 1 (B): text"]) is None
    assert header_columns(["Document: x"]) is None


# ------------------------------------------------------------
# Expansion
# ------------------------------------------------------------

def test_steps_question_expands_to_the_whole_peel_run_in_order():
    graph = _graph()
    analysis, base, expansion = _expand(
        graph, "What are the steps for the peel test?",
        ["0006", "0004", "0008", "0003"],
    )

    # before: three separate tables, header rows included
    assert {g.field for g in base.groups} == {"table_id"}
    assert any(c in base.chunk_ids for c in map(SHORT.get, HEADERS))

    assert [g.field for g in expansion.groups] == [SERIES_FIELD]
    assert _short(expansion.groups[0].chunk_ids) == PEEL_RUN
    assert _short(expansion.chunk_ids) == PEEL_RUN
    assert not set(expansion.chunk_ids) & {SHORT[h] for h in HEADERS}


def test_lap_shear_question_gets_only_the_lap_shear_run():
    graph = _graph()
    _, _, expansion = _expand(
        graph, "What are the steps for the lap shear test?",
        ["0010", "0014", "0012"],
    )

    assert _short(expansion.chunk_ids) == LAP_RUN


def test_seeds_in_both_runs_bring_both_runs_in_document_order():
    graph = _graph()
    _, _, expansion = _expand(
        graph, "What are the steps for the peel test?", ["0006", "0012"],
    )

    assert _short(expansion.chunk_ids) == PEEL_RUN + LAP_RUN


def test_a_run_left_out_stays_a_competing_alternative():
    graph = _graph()
    _, base, expansion = _expand(
        graph, "What are the steps for the peel test?",
        ["0006", "0004", "0008", "0012", "0003"],
    )

    assert _short(expansion.chunk_ids) == PEEL_RUN
    assert [a["value"] for a in base.alternatives] == ["table_005"]
    assert [a["value"] for a in expansion.alternatives] == ["table_005"]


def test_facts_are_not_widened_but_header_rows_are_dropped():
    graph = _graph()
    analysis, base, expansion = _expand(
        graph, "What is the tensile speed for the peel test?",
        ["0007", "0008", "0014"],
    )

    assert analysis.intent == "fact" and expansion.mode == "seeds"
    assert _short(base.standalone_ids) == ["0007", "0008", "0014"]
    assert expansion.groups == []
    assert _short(expansion.standalone_ids) == ["0008", "0014"]


def test_stats_and_flags_stay_consistent():
    graph = _graph()
    _, _, expansion = _expand(
        graph, "What are the steps for the peel test?", ["0006", "0004"],
    )

    assert expansion.stats["chunks"] == len(expansion.chunk_ids) == 3
    assert expansion.stats["groups"] == 1
    assert set(expansion.chunk_documents) == set(expansion.chunk_ids)
    assert expansion.stats["series"][0]["widened"] is True
    assert expansion.stats["series"][0]["runs"] == ["Peel Test Process"]


# ------------------------------------------------------------
# What the model is given
# ------------------------------------------------------------

def test_peel_steps_context_is_ordered_labelled_and_lossless():
    graph = _graph()
    analysis, _, expansion = _expand(
        graph, "What are the steps for the peel test?", ["0006", "0004"],
    )
    context = _context(graph, expansion, analysis)
    text = context.text

    assert context.verification["lossless"]
    assert "Procedure: Peel Test Process" in text
    assert "Lap Shear Strength Test" not in text
    assert "Work Instructinon( Steps )): Work Instructinon" not in text

    order = [
        text.index("Sample preparation"),
        text.index("Machine Start-up"),
        text.index("Fill the required details"),
        text.index("50 mm/min ± 5 mm/min). After"),
        text.index("Pass Criteria:-Eva to Backsheet:- 40N/cm"),
    ]
    assert order == sorted(order)
    assert "Eva to glass:- 60N/cm" in text


def test_both_runs_keep_document_order_and_each_keeps_its_label():
    graph = _graph()
    analysis, _, expansion = _expand(
        graph, "What are the steps for the peel test?", ["0006", "0012"],
    )
    context = _context(graph, expansion, analysis)
    text = context.text

    peel = text.index("Procedure: Peel Test Process")
    lap = text.index("Procedure: Lap Shear Strength Test")

    assert peel < lap
    assert context.verification["lossless"]
    assert text.index("40N/cm") < lap < text.index("(0.8 mm/min)")

    # 0012 shares a Check Points line with 0008; it must not be pulled
    # forward into the peel run
    assert _procedure_of(context, SHORT["0008"]).startswith(
        "Procedure: Peel Test Process")
    assert _procedure_of(context, SHORT["0012"]).startswith(
        "Procedure: Lap Shear Strength Test")


def test_each_tensile_speed_is_shown_under_its_own_procedure():
    graph = _graph()
    analysis, _, expansion = _expand(
        graph, "What is the tensile speed for the peel test?",
        ["0008", "0014", "0006"],
    )
    context = _context(graph, expansion, analysis)

    assert context.verification["lossless"]
    assert _procedure_of(context, SHORT["0008"]).startswith(
        "Procedure: Peel Test Process")
    assert _procedure_of(context, SHORT["0014"]).startswith(
        "Procedure: Lap Shear Strength Test")


def test_lap_shear_context_has_its_speed_and_pass_criteria_only():
    graph = _graph()
    analysis, _, expansion = _expand(
        graph, "What are the steps for the lap shear test?", ["0010", "0014"],
    )
    text = _context(graph, expansion, analysis).text

    assert "Procedure: Lap Shear Strength Test" in text
    assert "(0.8 mm/min)" in text
    assert "less than 50 %" in text
    assert "40N/cm" not in text


# ------------------------------------------------------------
# /answer is unchanged, and the feature can be switched off
# ------------------------------------------------------------

def test_base_assembler_has_no_series_behaviour():
    graph = _graph()
    analysis = analyze_query("What are the steps for the peel test?")
    seeds = [{"chunk_id": SHORT["0006"], "score": 1.0}]
    base = graph.expand(seeds, analysis)

    context = ContextAssembler(graph, TokenCounter("estimate"), 5000).assemble(
        base
    )

    assert "Procedure:" not in context.text
    assert "Continued table" not in context.text
    assert _short(base.chunk_ids) == ["0005", "0006"]

    ids = ["a", "b"]
    rest = {"a": ["x", "y"], "b": ["x", "z"]}
    assembler = ContextAssembler(graph)
    assert assembler._sections(ids, rest, "d", "any") == _build_sections(
        ids, rest, "d"
    )


def test_feature_flag_turns_everything_off():
    previous = os.environ.get("SERIES_EXPANSION_ENABLED")
    os.environ["SERIES_EXPANSION_ENABLED"] = "false"

    try:
        graph = _graph()
        analysis, base, expansion = _expand(
            graph, "What are the steps for the peel test?", ["0006", "0004"],
        )
        context = _context(graph, expansion, analysis)

        assert get_index(graph).empty
        assert expansion is base
        assert "Procedure:" not in context.text
    finally:
        if previous is None:
            del os.environ["SERIES_EXPANSION_ENABLED"]
        else:
            os.environ["SERIES_EXPANSION_ENABLED"] = previous


# ------------------------------------------------------------
# Other documents (synthetic)
# ------------------------------------------------------------

def _header(columns):
    return "\n".join(f"Column {i} ({c}): {c}" for i, c in enumerate(columns))


def _doc(title, tables, doc_key="guide"):
    """tables: list of (columns, [row text, ...]); returns payload records."""

    records = []
    number = 0

    for t, (columns, rows) in enumerate(tables):
        table_id = f"table_{t:03d}"
        bodies = [_header(columns)] + [
            f"Column 0 ({columns[0]}): {row}" for row in rows
        ]

        for r, body in enumerate(bodies):
            number += 1
            row_id = f"{table_id}_row_{r:03d}"
            records.append(
                {
                    "id": f"{doc_key}:chunk_{number:04d}",
                    "chunk_id": f"{doc_key}:chunk_{number:04d}",
                    "doc_key": doc_key,
                    "text": (
                        f"Document: {title}\nTable: {table_id}\n"
                        f"Row: {row_id}\n{body}"
                    ),
                    "retrieval_eligible": True,
                    "metadata": {
                        "document_id": f"{doc_key}_doc",
                        "source": {"table_id": table_id, "row_id": row_id},
                    },
                }
            )

    return records


def _seeds(records, numbers):
    return [
        {"chunk_id": records[n]["chunk_id"], "score": 1.0 - 0.05 * i}
        for i, n in enumerate(numbers)
    ]


def _analysis():
    return SimpleNamespace(
        intent="list", needs_all_related=False, wants_summary=False,
        expected_count=None, keywords=["steps"], document_scope=[],
    )


def test_tables_with_different_headers_are_left_alone():
    records = _doc(
        "Widget Guide",
        [(["Step", "Note"], ["one", "two"]), (["Part", "Qty"], ["a", "b"])],
    )
    graph = RelationshipGraph(records)
    base = graph.expand(_seeds(records, [1]), _analysis())

    assert get_index(graph).empty
    assert apply_series(base, graph, _analysis()) is base


def test_a_different_table_between_two_equal_headers_breaks_the_series():
    same = ["Step", "Note"]
    records = _doc(
        "Widget Guide",
        [
            (same, ["one", "two"]),
            (["Part", "Qty"], ["a", "b"]),
            (same, ["three", "four"]),
        ],
    )

    assert get_index(RelationshipGraph(records)).empty


def test_series_without_a_matching_heading_is_one_run_in_full():
    same = ["Step", "Note"]
    records = _doc(
        "Widget Guide",
        [
            (same, ["Prepare:- cut it", "Mount:- fix it"]),
            (same, ["Run:- start it"]),
            (same, ["Check:- measure it"]),
        ],
    )
    graph = RelationshipGraph(records)
    series = get_index(graph).series

    assert len(series) == 1 and len(series[0].runs) == 1
    assert series[0].runs[0].title is None

    expansion = apply_series(
        graph.expand(_seeds(records, [4]), _analysis()), graph, _analysis()
    )
    context = ContextAssemblerV2(graph, TokenCounter("estimate"), 5000).assemble_v2(
        expansion, _analysis()
    )

    assert len(expansion.chunk_ids) == 4
    assert "Continued table" in context.text
    assert context.verification["lossless"]
    assert context.text.index("cut it") < context.text.index("measure it")


def test_a_cut_run_is_reported_not_silent():
    same = ["Step", "Note"]
    records = _doc(
        "Widget Guide",
        [(same, [f"row {i}" for i in range(3)]) for _ in range(2)],
    )
    graph = RelationshipGraph(records, ExpansionSettings(max_group_size=4))
    expansion = apply_series(
        graph.expand(_seeds(records, [2]), _analysis()), graph, _analysis()
    )
    group = expansion.groups[0]

    assert group.field == SERIES_FIELD and group.truncated
    assert len(group.chunk_ids) == 4
    assert any(
        w.startswith("group_truncated_size_limit") for w in expansion.warnings
    )


# ------------------------------------------------------------
# Wiring in /answer_v2
# ------------------------------------------------------------

def test_orchestrator_v2_expands_through_the_series_step_only():
    from orchestrator_v2 import OrchestratorV2

    source = (ROOT / "orchestrator_v2.py").read_text(encoding="utf-8")

    # graph.expand is called in exactly one place: the v2 wrapper
    assert source.count("graph.expand(") == 1
    assert source.count("self._expand(") == 3

    graph = _graph()
    analysis = analyze_query("What are the steps for the peel test?")
    seeds = [{"chunk_id": SHORT["0006"], "score": 1.0}]
    expansion = OrchestratorV2._expand(SimpleNamespace(), graph, seeds, analysis)

    assert _short(expansion.chunk_ids) == PEEL_RUN

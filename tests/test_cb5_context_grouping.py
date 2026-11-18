"""C5b: sibling records must be grouped consistently in the context.

Regression for Q037: lines that repeat by coincidence across unrelated
groups (for example "Slot number: 1" in two different sets) used to split
one set into two differently formatted blocks.

Stubs and synthetic records only: no Qdrant, no model.
"""

import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from context_assembler import (  # noqa: E402
    ContextAssembler,
    TokenCounter,
    _build_sections,
    verify_blocks,
    Block,
)
from orchestrator import (  # noqa: E402
    Orchestrator,
    _evidence_assembly_metrics,
)
from orchestrator_v2 import OrchestratorV2  # noqa: E402
from relationship_graph import RelationshipGraph  # noqa: E402

BASE = (
    "Diagram: Process turtle diagram - PROCESS: FINAL QUALITY CONTROL\n"
    "Page: 1\nMain effect: PROCESS: FINAL QUALITY CONTROL\n"
)


def _chunk(number, cause, category, category_id, slot):
    return {
        "id": f"turtle:rel_{number:03d}",
        "doc_key": "turtle",
        "chunk_type": "process_section",
        "text": (
            BASE
            + f"Cause: {cause}\nCategory: {category}\n"
            + f"Declared category field: {category_id}\n"
            + f"Cell: C{number}\nSlot number: {slot}"
        ),
        "metadata": {"category_id": category_id, "effect_id": "process"},
    }


def _scenario():
    outputs = [
        _chunk(26, "Conformity of Modules", "Outputs", "sec_outputs", 1),
        _chunk(27, "Non conforming Modules", "Outputs", "sec_outputs", 2),
        _chunk(28, "FQC Check sheet", "Outputs", "sec_outputs", 3),
        _chunk(29, "OBA check sheet", "Outputs", "sec_outputs", 4),
    ]
    objectives = [
        _chunk(38, "100% Visual Inspection", "Objectives", "sec_obj", 1),
        _chunk(39, "Non Conforming Product", "Objectives", "sec_obj", 2),
    ]
    filler = [
        _chunk(50 + i, f"Support {i}", "Support", "sec_support", i + 1)
        for i in range(6)
    ]

    return outputs + objectives + filler


def _expansion(ids):
    return SimpleNamespace(
        groups=[],
        standalone_ids=list(ids),
        linked_ids=[],
        chunk_ids=list(ids),
        chunk_documents={i: "turtle" for i in ids},
        flags={},
        warnings=[],
    )


def _assemble(order):
    records = _scenario()
    graph = RelationshipGraph(records)
    assembler = ContextAssembler(graph, TokenCounter("estimate"), 3000)

    return assembler.assemble(_expansion(order))


Q037_ORDER = [
    "turtle:rel_027", "turtle:rel_026", "turtle:rel_029",
    "turtle:rel_028", "turtle:rel_039", "turtle:rel_038",
]


def test_coincidental_repeats_do_not_split_a_group():
    rest = {
        "b": ["Cause: B", "Category: Outputs", "Declared: sec_out", "Slot: 2"],
        "a": ["Cause: A", "Category: Outputs", "Declared: sec_out", "Slot: 1"],
        "d": ["Cause: D", "Category: Outputs", "Declared: sec_out", "Slot: 4"],
        "c": ["Cause: C", "Category: Outputs", "Declared: sec_out", "Slot: 3"],
        "e": ["Cause: E", "Category: Obj", "Declared: sec_obj", "Slot: 1"],
        "f": ["Cause: F", "Category: Obj", "Declared: sec_obj", "Slot: 2"],
    }

    sections, reordered = _build_sections(
        ["b", "a", "d", "c", "e", "f"], rest, "turtle"
    )

    assert [[m.chunk_id for m in s.members] for s in sections] == [
        ["b", "a", "d", "c"],
        ["e", "f"],
    ]
    assert sections[0].header == ["Category: Outputs", "Declared: sec_out"]
    assert sections[1].header == ["Category: Obj", "Declared: sec_obj"]
    assert reordered is False


def test_q037_outputs_are_one_block_with_one_heading():
    assembled = _assemble(Q037_ORDER)

    outputs_blocks = [
        section
        for block in assembled.blocks
        for section in block.sections
        if "Category: Outputs" in section.header
    ]

    assert len(outputs_blocks) == 1
    assert len(outputs_blocks[0].members) == 4
    assert assembled.text.count("Category: Outputs") == 1


def test_q037_no_member_repeats_its_category_inline():
    assembled = _assemble(Q037_ORDER)

    for block in assembled.blocks:
        for section in block.sections:
            for member in section.members:
                if "Category: Outputs" in section.header:
                    assert "Category: Outputs" not in member.lines


def test_every_chunk_present_exactly_once_and_lossless():
    assembled = _assemble(Q037_ORDER)

    assert assembled.verification["lossless"] is True
    assert assembled.verification["duplicates"] == []
    assert assembled.verification["missing"] == []
    assert sorted(
        r["chunk_id"] for r in assembled.references.values()
    ) == sorted(Q037_ORDER)


def test_listing_uses_one_heading_for_the_set():
    assembled = _assemble(Q037_ORDER)
    listing = assembled.listing()

    assert listing.count("Category: Outputs") == 1
    assert sum(1 for line in listing.splitlines() if line[:1].isdigit()) == 6


def test_exhaustive_listing_returns_every_member_without_model_generation():
    expansion = _expansion(Q037_ORDER)
    assembled = _assemble(Q037_ORDER)

    for orchestrator_type in (Orchestrator, OrchestratorV2):
        listing, numbers = orchestrator_type._generate_listing(
            orchestrator_type.__new__(orchestrator_type),
            expansion,
            assembled,
        )

        assert listing == assembled.listing()
        assert sum(
            1 for line in listing.splitlines() if line[:1].isdigit()
        ) == 6
        assert numbers == sorted(assembled.references)


def test_exhaustive_listing_rejects_an_expansion_assembly_count_mismatch():
    expansion = _expansion(Q037_ORDER[:-1])
    assembled = _assemble(Q037_ORDER)

    try:
        Orchestrator._generate_listing(None, expansion, assembled)
    except RuntimeError as exc:
        assert "expanded=5, assembled=6" in str(exc)
    else:
        raise AssertionError("a partial expansion must not be presented as complete")


def test_evidence_assembly_diagnostics_report_all_six_records():
    expansion = _expansion(Q037_ORDER)
    assembled = _assemble(Q037_ORDER)

    metrics = _evidence_assembly_metrics(expansion, assembled)

    assert metrics == {
        "expanded_record_count": 6,
        "assembled_member_count": 6,
        "assembled_reference_count": 6,
        "lossless": True,
        "missing_record_count": 0,
        "duplicate_record_count": 0,
    }


def test_clean_groups_are_unchanged():
    rest = {
        "a": ["Cause: A", "Category: X", "Cell: 1"],
        "b": ["Cause: B", "Category: X", "Cell: 2"],
        "c": ["Cause: C", "Category: Y", "Cell: 3"],
        "d": ["Cause: D", "Category: Y", "Cell: 4"],
    }

    sections, reordered = _build_sections(list(rest), rest, "doc")

    assert [s.header for s in sections] == [["Category: X"], ["Category: Y"]]
    assert reordered is False


def test_random_inputs_stay_lossless():
    rng = random.Random(7)
    vocabulary = [f"line {i}" for i in range(12)]

    for _ in range(300):
        ids = [f"id{i}" for i in range(rng.randint(2, 9))]
        rest = {
            i: [f"unique {i}"] + rng.sample(vocabulary, rng.randint(0, 6))
            for i in ids
        }

        sections, _ = _build_sections(ids, rest, "doc")
        block = Block("doc", "x", [], sections)
        report = verify_blocks([block], rest)

        assert report["lossless"], (ids, rest, report)
        assert Counter(
            m.chunk_id for s in sections for m in s.members
        ) == Counter(ids)

import numpy as np

from guardrails import (
    answer_blocks,
    check_answer,
    filter_valid_ocr_references,
    validate_embedding,
    validate_ocr_references,
    verify_final_answer,
)


class FakeGraph:
    def __init__(self, texts):
        self.texts = texts

    def get(self, chunk_id, document):
        return {"text": self.texts[chunk_id]}


TEXTS = {
    "c1": "Cause: No EL testing before lamination\nTemperature: +150 C, pressure 0.50 bar",
    "c2": "Cause: Inadequate pre-lamination inspection\nSoak time 1,000 s",
    "c3": "Risk: Subjective inspection judgment\nBacksheet:-40N",
}
REFS = {
    1: {"chunk_id": "c1", "document": "d", "locator": {"page": 6}},
    2: {"chunk_id": "c2", "document": "d", "locator": {"page": 7}},
    3: {"chunk_id": "c3", "document": "d", "locator": {"page": 9}},
}
GRAPH = FakeGraph(TEXTS)


def run(answer, refs=REFS):
    return check_answer(answer, refs, GRAPH)


# ---------------- unchanged helpers ----------------

def test_embedding_guard_accepts_normalized_vector():
    assert validate_embedding(np.array([0.6, 0.8], dtype=np.float32), 2).passed


def test_embedding_guard_rejects_nan_and_zero():
    assert not validate_embedding(np.array([float("nan"), 1.0]), 2).passed
    assert not validate_embedding(np.array([0.0, 0.0]), 2).passed


def test_ocr_guard_rejects_missing_asset_and_accepts_well_formed():
    bad = {1: {"document": "doc", "ocr_text": "hello", "ocr_score": 0.9, "ocr_semantic_score": 0.8}}
    good = {1: {"asset_id": "img-1", "document": "doc", "ocr_text": "100 mm", "ocr_score": 1.0, "ocr_semantic_score": 0.9}}
    assert not validate_ocr_references(bad).passed
    assert validate_ocr_references(good).passed


def test_ocr_filter_keeps_valid_references_when_another_is_malformed():
    valid = {
        "asset_id": "img-1",
        "document": "doc",
        "ocr_text": "100 mm",
        "ocr_score": 1.0,
        "ocr_semantic_score": 0.9,
    }
    refs, report = filter_valid_ocr_references({
        1: {"document": "doc", "ocr_text": "broken"},
        2: valid,
    })

    assert list(refs) == [2]
    assert report.passed and report.reason == "passed_with_omissions"
    assert report.metrics["invalid_references"] == [1]


def test_answer_blocks_join_indented_continuation_lines():
    blocks = answer_blocks("- first line\n  continues here [1]\n- second [2]")
    assert [b["citations"] for b in blocks] == [{1}, {2}]


# ---------------- numbers: format differences are not errors ----------------

def test_plus_sign_thousands_separator_and_trailing_zero_are_the_same_number():
    assert run("Temperature is 150 C [1].")[1].passed
    assert run("Pressure is 0.5 bar [1].")[1].passed
    assert run("Soak time is 1000 s [2].")[1].passed


def test_negative_number_still_must_match_its_sign():
    assert not run("Backsheet load is 40 N [3].")[1].passed
    assert run("Backsheet load is -40 N [3].")[1].passed
    assert not run("Soak time is -1000 s [2].")[1].passed


def test_numeric_guard_preserves_unicode_minus_ranges_and_tolerances():
    graph = FakeGraph({
        "signed": "Setpoint: −0.5 C\nWindow: 10–20 mm\nSpeed: 50 ± 5 mm/min",
    })
    refs = {1: {"chunk_id": "signed", "document": "d"}}

    assert check_answer(
        "Setpoint is -0.5 C; window is 10-20 mm; speed is 50 ± 5 mm/min [1].",
        refs,
        graph,
    )[1].passed
    assert not check_answer(
        "Setpoint is +0.5 C; window is 10-20 mm; speed is 50 ± 5 mm/min [1].",
        refs,
        graph,
    )[1].passed
    assert not check_answer(
        "Setpoint is -0.5 C; window is 10-20 mm; speed is 50 ± 6 mm/min [1].",
        refs,
        graph,
    )[1].passed


def test_numeric_guard_does_not_discard_percent_sign():
    graph = FakeGraph({"percentage": "Loss limit: 50%"})
    refs = {1: {"chunk_id": "percentage", "document": "d"}}

    assert check_answer("The loss limit is 50% [1].", refs, graph)[1].passed
    assert not check_answer("The loss limit is 50 [1].", refs, graph)[1].passed

def test_numeric_guard_accepts_whitespace_before_percent_in_evidence():
    graph = FakeGraph({"percentage": "Loss limit: 50 %"})
    refs = {1: {"chunk_id": "percentage", "document": "d"}}

    assert check_answer(
        "The loss limit is 50% [1].",
        refs,
        graph,
    )[1].passed

    assert check_answer(
        "The loss limit is 50 % [1].",
        refs,
        graph,
    )[1].passed

    assert not check_answer(
        "The loss limit is 50 [1].",
        refs,
        graph,
    )[1].passed

def test_number_hidden_in_a_cited_item_is_removed_but_other_items_stay():
    answer = "- No EL testing before lamination [1]\n- Lamination runs at 180 C [1]"
    text, report = run(answer)
    assert report.passed and report.reason == "passed_with_omissions"
    assert "180" not in text and "No EL testing" in text
    assert report.metrics["numeric_failures"][0]["unsupported_numbers"] == ["180"]


def test_answer_whose_only_item_has_an_invented_number_is_blocked():
    report = run("Lamination runs at 180 C [1].")[1]
    assert not report.passed and report.reason == "unsupported_numeric_claims"


def test_number_cited_to_the_wrong_reference_is_not_treated_as_invented():
    assert run("Soak time is 1000 s [1].")[1].passed


# ---------------- locator, counts, labels ----------------

def test_page_number_is_grounded_by_the_cited_reference_locator():
    assert run("The risk is subjective inspection judgment (page 9) [3].")[1].passed
    assert not run("The risk is subjective inspection judgment (page 7) [3].")[1].passed


def test_a_number_that_only_matches_a_locator_without_naming_it_is_not_grounded():
    assert not run("Pressure was 7 bar [2].")[1].passed


def test_counts_the_answer_derives_itself_are_allowed():
    assert run("There are 2 causes: no EL testing [1] and inadequate inspection [2].")[1].passed
    items = "\n".join(f"- cause {i} [1]" for i in range(1, 4))
    assert run("The 3 causes are:\n" + items)[1].passed


def test_lead_in_step_labels_headings_and_list_numbering_are_ignored():
    assert run("These are the 7 steps:\n1. No EL testing before lamination [1]")[1].passed
    assert run("Step 2: no EL testing before lamination [1]")[1].passed
    assert run("## Section 9\nNo EL testing before lamination [1]")[1].passed


# ---------------- citations are repaired, not punished ----------------

def test_nonexistent_citation_marker_is_removed_and_the_answer_is_kept():
    text, report = run("No EL testing before lamination [1][9] and inspection [2, 9].")
    assert report.passed and report.metrics["invalid_citations"] == [9]
    assert "9" not in text and "[1]" in text and "[2]" in text


def test_answer_without_citations_is_not_blocked():
    report = run("The cause is no EL testing before lamination.")[1]
    assert report.passed and report.metrics["uncited_items"] == 1


def test_uncited_item_with_a_grounded_number_passes():
    assert run("Pressure is 0.5 bar.")[1].passed


# ---------------- fail-open only where the data is the problem ----------------

def test_unreadable_evidence_is_reported_unverified_not_blocked():
    report = check_answer("Pressure is 9 bar [1].", {1: {"chunk_id": "x", "document": "d"}}, FakeGraph({"x": ""}))[1]
    assert report.passed and report.reason == "passed_unverified"


def test_linked_image_ocr_references_are_read():
    for kind in ("linked_image_ocr", "image_ocr"):
        refs = {1: {"evidence_type": kind, "asset_id": "i", "document": "d", "ocr_text": "scale is 100 mm"}}
        assert verify_final_answer("The scale is 100 mm [1].", refs, None).passed


def test_empty_answer_is_blocked():
    assert not verify_final_answer("  ", REFS, GRAPH).passed

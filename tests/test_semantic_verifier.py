from semantic_verifier import verify_semantic_claims, verify_semantic_claims_with_salvage as verify

TEXTS = {
    "c1": "Cause: No EL testing before lamination\nEffect: Cell Cracks (Micro / Macro Cracks) after lamination\nPressure 0.5 bar",
    "c2": "Cause: Inadequate calibration of laminator thermocouples\nEffect: Temperature drift during lamination",
}
REFS2 = {
    1: {"chunk_id": "c1", "document": "d"},
    2: {"chunk_id": "c2", "document": "d"},
}


class Graph:
    def get(self, chunk_id, document):
        return {"text": TEXTS[chunk_id]}


class ExplodingLLM:
    def complete(self, system, user):
        raise AssertionError("the claim check must not call an LLM")


def run(answer):
    return verify(answer, REFS2, Graph(), ExplodingLLM())


def test_supported_answer_passes_with_zero_llm_calls():
    outcome = run("- No EL testing before lamination causes cell cracks [1]\n- Inadequate calibration of laminator thermocouples causes temperature drift [2]")
    assert outcome.report.passed and outcome.report.reason == "passed"
    assert outcome.verifier_attempts == 0 and outcome.report.metrics["verifier_attempts"] == 0


def test_uncited_closing_sentence_no_longer_withholds_the_answer():
    outcome = run("- No EL testing before lamination causes cell cracks [1]\n\nThese are the documented causes of cell cracks after lamination.")
    assert outcome.report.passed
    assert "No EL testing" in outcome.answer


def test_a_paraphrase_of_the_evidence_is_kept():
    outcome = run("Cell cracks after lamination happen because nobody carries out EL testing beforehand [1].")
    assert outcome.report.passed and outcome.report.reason == "passed"


def test_fabricated_item_is_removed_and_the_rest_is_kept():
    outcome = run(
        "- No EL testing before lamination causes cell cracks [1]\n"
        "- Supplier audits and vendor scorecards reduce shipping delays across regions [2]"
    )
    assert outcome.report.passed and outcome.report.reason == "passed_with_omissions"
    assert "vendor" not in outcome.answer and "EL testing" in outcome.answer
    assert outcome.report.metrics["omitted_claim_count"] == 1


def test_answer_made_only_of_fabricated_claims_is_blocked():
    outcome = run("Quarterly revenue forecasts depend heavily on enterprise licensing renewals across multiple regions [1].")
    assert not outcome.report.passed and outcome.report.reason == "unsupported_semantic_claims"


def test_short_claims_are_never_judged():
    assert run("Yes, that is documented [1].").report.passed


def test_claim_cited_to_the_wrong_reference_is_kept_and_noted():
    outcome = run("Inadequate calibration of thermocouples causes temperature drift [1].")
    assert outcome.report.passed
    assert len(outcome.report.metrics["misattributed_claims"]) == 1


def test_flagged_reference_does_not_cancel_a_claim_its_text_supports():
    refs = {
        1: {**REFS2[1], "flags": ["low_confidence_edge"]},
        2: REFS2[2],
    }

    outcome = verify(
        "No EL testing before lamination causes cell cracks [1].",
        refs,
        Graph(),
        ExplodingLLM(),
    )

    assert outcome.report.passed
    assert "No EL testing" in outcome.answer
    check = outcome.report.checks[0]["detail"]
    assert check["verdict"] == "supported"
    assert check["flagged_citations"] == [1]


def test_claim_decision_reports_the_overlap_reason_and_measurements():
    outcome = run(
        "Quarterly revenue forecasts depend heavily on enterprise licensing "
        "renewals across multiple regions [1]."
    )

    detail = outcome.report.checks[0]["detail"]
    assert detail["reason"] == "token_overlap_below_threshold"
    assert detail["cited_token_overlap"] < detail["minimum_token_overlap"]
    assert outcome.report.metrics["verifier_type"] == "deterministic_token_overlap"


def test_list_label_is_removed_when_all_its_items_are_removed():
    outcome = run(
        "* Documented causes:\n  * No EL testing before lamination causes cell cracks [1]\n"
        "* Unrelated:\n  * Supplier audits and vendor scorecards reduce shipping delays across regions [2]"
    )
    assert "Unrelated" not in outcome.answer and "Documented causes" in outcome.answer


def test_invented_number_is_removed_by_the_numeric_stage():
    outcome = run("- No EL testing before lamination causes cell cracks [1]\n- Pressure was 9 bar [1]")
    assert outcome.report.reason == "passed_with_omissions" and "9 bar" not in outcome.answer


def test_report_only_wrapper_matches_the_outcome():
    assert verify_semantic_claims("No EL testing before lamination causes cell cracks [1]", REFS2, Graph()).passed


def test_caveat_line_about_a_flagged_record_is_kept():
    refs = {**REFS2, 2: {**REFS2[2], "flags": ["has_warnings", "low_confidence_edge"]}}
    answer = (
        "- No EL testing before lamination causes cell cracks [1]\n"
        "- Caveat: this record carries a low-confidence flag, so treat it with care [2]"
    )
    outcome = verify(answer, refs, Graph(), ExplodingLLM())
    assert outcome.report.reason == "passed" and "low-confidence" in outcome.answer


def test_a_warning_word_does_not_excuse_a_fabricated_claim_on_an_unflagged_record():
    answer = (
        "- No EL testing before lamination causes cell cracks [1]\n"
        "- Warning: supplier audits and vendor scorecards reduce shipping delays across regions [2]"
    )
    outcome = verify(answer, REFS2, Graph(), ExplodingLLM())
    assert outcome.report.reason == "passed_with_omissions" and "vendor" not in outcome.answer

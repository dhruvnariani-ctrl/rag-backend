"""Tests for redaction.py. Run: python -m pytest tests/test_redaction.py -q"""
from dataclasses import dataclass, field
from typing import Any

import pytest

import redaction as R


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("REDACTION_ENABLED", "REDACTION_IMAGES", "REDACTION_CAVEAT",
                 "REDACTION_URLS", "REDACTION_FAIL_CLOSED"):
        monkeypatch.delenv(name, raising=False)
    R.reset_registry()
    yield
    R.reset_registry()


# ---- text that must NOT change (existing answers stay as they are) ----------

UNCHANGED = [
    "Peel strength must be at least 40 N/cm [1].",
    "X-AXIS SET POSITION(mm) 0.8 AXIS SPEED 50 ACTUAL WEIGHT(N) 9",
    "Cemented joint 12,5 + 0,25 and 100 + 0,25 Top glass thickness",
    "Tensile speed is 100 mm/min. Step 6: press NEXT.",
    "Standard IEC 61215-2 and ISO 9001:2015 apply.",
    "Recorded on 2026-10-29 10:15 at 23 +/- 2 C.",
    "Temperature +50 100 200 range",
    "Document control is described in section 4.2.1.",
    "Procedure number 3 applies. Form no 12 is attached.",
    "Doc No: Revision",
    "Contact the HR department for leave policy.",
    "pH: 7.2 8.5 9.0 10",
    "Cell: 6 8 10 12 14 16",
    "HR policies: leave, travel and expense rules.",
    "",
]


@pytest.mark.parametrize("text", UNCHANGED)
def test_ordinary_text_is_untouched(text):
    assert R.redact_text(text) == text
    assert R.find_spans(text) == []


# ---- what must be redacted ---------------------------------------------------

def test_email():
    out = R.redact_text("CEO email: ceo@avaada.com, HR hr.head@avaada.co.in")
    assert "@" not in out
    assert out.count("[REDACTED: email]") == 2


@pytest.mark.parametrize("text", [
    "Call +91 98200 12345 today",
    "Mobile: 98200 12345",
    "98200-12345 is the helpline",
    "Phone: 022-2345678",
    "Tel: +1 (555) 123-4567",
    "Mobile no. : 09820012345",
])
def test_phone(text):
    out = R.redact_text(text)
    assert "[REDACTED: phone]" in out
    assert not any(ch.isdigit() for ch in out.replace("[REDACTED: phone]", "")) or "No" in text


def test_document_number_label_and_bare_repeat():
    first = "Doc No: AVEL/B/IMS/R-001 Rev 02"
    assert R.redact_text(first) == "Doc No: [REDACTED: document number] Rev 02"
    # learned: a bare repeat elsewhere is redacted too
    assert R.redact_text("Footer AVEL/B/IMS/R-001 page 2") == "Footer [REDACTED: document number] page 2"
    # but a different number with no label is left alone
    assert R.redact_text("Footer QP-77 page 2") == "Footer QP-77 page 2"


@pytest.mark.parametrize("text,value", [
    ("Document Number: QMS-WI-014", "QMS-WI-014"),
    ("SOP No. AVA/SOP/07", "AVA/SOP/07"),
    ("Form No | FRM-2201-A", "FRM-2201-A"),
    ("WI No: WI.PL.05", "WI.PL.05"),
    ("Column 2 (Record Number): Doc No: AVEL/B/IMS/R&D/FM/48", "AVEL/B/IMS/R&D/FM/48"),
])
def test_document_number_variants(text, value):
    out = R.redact_text(text)
    assert value not in out and "[REDACTED: document number]" in out


def test_contact_value():
    out = R.redact_text("HR Contact: Rahul Shah, ext 22\nNext line stays")
    assert out == "HR Contact: [REDACTED: contact]\nNext line stays"


def test_idempotent():
    once = R.redact_text("Doc No: AB-123 mail a@b.com Phone: +91 98200 12345 Contact: X Y")
    assert R.redact_text(once) == once


def test_urls_are_opt_in(monkeypatch):
    text = "See https://intranet.example.com/policy"
    assert R.redact_text(text) == text
    monkeypatch.setenv("REDACTION_URLS", "true")
    assert "[REDACTED: link]" in R.redact_text(text)


def test_disabled(monkeypatch):
    monkeypatch.setenv("REDACTION_ENABLED", "false")
    assert R.redact_text("a@b.com") == "a@b.com"
    assert R.redact_for_prompt("a@b.com", "x@y.com") == ("a@b.com", "x@y.com", "")


def test_citation_markers_and_numbers_survive():
    out = R.redact_text("- Contact is a@b.com [1]\n- Minimum 40 N [2]")
    assert "[1]" in out and "[2]" in out and "40 N" in out


# ---- deep structures ---------------------------------------------------------

def test_deep_skips_identifier_keys():
    data = {"chunk_id": "a@b.com", "asset_id": "image5", "ocr_text": "mail a@b.com",
            "nested": [{"text": "Phone: 022-2345678"}], "n": 3}
    out, n = R.redact_deep(data)
    assert out["chunk_id"] == "a@b.com" and out["asset_id"] == "image5"
    assert out["ocr_text"] == "mail [REDACTED: email]"
    assert out["nested"][0]["text"] == "Phone: [REDACTED: phone]"
    assert out["n"] == 3 and n == 2


# ---- prompt hook ---------------------------------------------------------------

def test_prompt_hook_adds_note_only_when_needed():
    ev, ctx, note = R.redact_for_prompt("Peel 40 N", "USER: hi")
    assert (ev, ctx, note) == ("Peel 40 N", "USER: hi", "")
    ev, ctx, note = R.redact_for_prompt("HR mail hr@x.com", "ASSISTANT: ceo@x.com")
    assert "@" not in ev and "@" not in ctx and note == R.RESTRICTED_NOTE


# ---- result object --------------------------------------------------------------

@dataclass
class FakeAnswer:
    status: str = "answered"
    answer: Any = None
    citations: list = field(default_factory=list)
    references: list = field(default_factory=list)
    images: list = field(default_factory=list)
    clarification: Any = None
    user_message: Any = None
    caveats: list = field(default_factory=list)
    reason: str = ""
    verdict: Any = None


def _sample():
    return FakeAnswer(
        answer="HR contact is hr@x.com [1]. Peel is 40 N [2].",
        citations=[1, 2],
        references=[
            {"number": 1, "chunk_id": "c1", "document": "hr", "text": "mail hr@x.com"},
            {"number": 2, "evidence_type": "image_ocr", "asset_id": "image9",
             "document": "peel", "ocr_text": "Doc No: AB-123 Peel 40 N"},
        ],
        images=[{"asset_id": "image9", "document": "peel", "url": "u"},
                {"asset_id": "image1", "document": "peel", "url": "u"}],
        verdict={"metrics": {"x": 1}},
    )


def test_result_is_redacted_and_images_flagged_by_default():
    out = R.protect_result(_sample())
    assert "hr@x.com" not in out.answer and "40 N" in out.answer and "[1]" in out.answer
    assert out.references[0]["text"] == "mail [REDACTED: email]"
    assert "AB-123" not in out.references[1]["ocr_text"]
    assert out.references[1]["asset_id"] == "image9"           # ids untouched
    flagged = {i["asset_id"]: i.get("restricted") for i in out.images}
    assert flagged == {"image9": True, "image1": None}          # flag only, nothing removed
    assert R.CAVEAT_TEXT in out.caveats
    assert out.verdict["redaction"]["restricted_images"] == ["image9"]
    assert out.verdict["metrics"] == {"x": 1}


def test_hide_mode_removes_restricted_images(monkeypatch):
    monkeypatch.setenv("REDACTION_IMAGES", "hide")
    out = R.protect_result(_sample())
    assert [i["asset_id"] for i in out.images] == ["image1"]


def test_images_off(monkeypatch):
    monkeypatch.setenv("REDACTION_IMAGES", "off")
    out = R.protect_result(_sample())
    assert all("restricted" not in i for i in out.images)


def test_clean_result_is_not_modified():
    clean = FakeAnswer(answer="Peel is 40 N [1].", citations=[1],
                       references=[{"number": 1, "chunk_id": "c", "document": "peel", "text": "40 N"}],
                       images=[{"asset_id": "image1", "document": "peel"}], verdict={"metrics": {}})
    before = repr(clean)
    out = R.protect_result(clean)
    assert repr(out) == before and "redaction" not in out.verdict and out.caveats == []


def test_known_restricted_asset_is_flagged_without_ocr_in_result():
    res = FakeAnswer(answer="ok", images=[{"asset_id": "image3", "document": "Peel"}])
    out = R.protect_result(res, {("peel", "image3")})
    assert out.images[0]["restricted"] is True


def test_fail_open_and_fail_closed(monkeypatch):
    class Boom(FakeAnswer):
        @property
        def references(self):
            raise RuntimeError("boom")
        @references.setter
        def references(self, v):
            pass
    res = Boom(answer="a@b.com")
    assert R.protect_result(res).answer == "a@b.com"            # fails open
    monkeypatch.setenv("REDACTION_FAIL_CLOSED", "true")
    res = Boom(answer="a@b.com")
    assert R.protect_result(res).answer is None


# ---- engine wrapper ---------------------------------------------------------------

class FakeGraph:
    class _D:
        def __init__(self, records): self.records = records
    def __init__(self):
        self.documents = ["wi"]
        self._docs = {"wi": self._D({"c1": {"text": "Doc No: AVEL-WI-09 header"},
                                     "c2": {"text": "footer AVEL-WI-09 ok"}})}


class FakeEngine:
    def __init__(self):
        self.graph = FakeGraph()
        self.image_client = None
        self.llm = object()
        self.seen = None
    def answer(self, question, documents=None, conversation_context=""):
        self.seen = conversation_context
        return FakeAnswer(answer="Number AVEL-WI-09 and mail a@b.com", citations=[1])


def test_engine_wrapper():
    eng = FakeEngine()
    wrapped = R.RedactingEngine(eng)
    assert wrapped.llm is eng.llm                                # pass-through
    out = wrapped.answer("q?", documents=["wi"], conversation_context="USER: mail x@y.com")
    assert eng.seen == "USER: mail [REDACTED: email]"
    assert "AVEL-WI-09" not in out.answer and "a@b.com" not in out.answer
    # no conversation_context kwarg is passed when none was given
    out2 = wrapped.answer("q?")
    assert eng.seen == ""


def test_engine_wrapper_disabled_is_transparent(monkeypatch):
    monkeypatch.setenv("REDACTION_ENABLED", "false")
    out = R.RedactingEngine(FakeEngine()).answer("q?")
    assert "a@b.com" in out.answer

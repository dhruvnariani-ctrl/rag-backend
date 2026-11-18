from types import SimpleNamespace

import pytest

import answer_api
import answer_v2_api
from answer_api import AnswerRequest, _run_conversation_answer
from answer_v2_api import AnswerV2Request, _run_v2_answer


class RecordingEngine:
    def __init__(self):
        self.calls = []

    def answer(self, question, documents=None, conversation_context=""):
        self.calls.append((question, documents, conversation_context))
        return SimpleNamespace(answer=f"answer to {question}", caveats=[])


class BrokenReadMemory:
    def get_context(self, conversation_id):
        raise RuntimeError("database unavailable")

    def add_message(self, conversation_id, role, content):
        raise RuntimeError("database unavailable")


@pytest.mark.parametrize(
    ("runner", "request_type"),
    [
        (_run_conversation_answer, AnswerRequest),
        (_run_v2_answer, AnswerV2Request),
    ],
)
def test_memory_read_failure_does_not_block_answer(
    monkeypatch,
    runner,
    request_type,
):
    monkeypatch.setattr(
        answer_api,
        "_get_memory",
        lambda app: BrokenReadMemory(),
    )
    engine = RecordingEngine()
    request = request_type(
        question="What changed?",
        conversation_id="broken-memory",
    )

    result = runner(request, engine, SimpleNamespace(state=SimpleNamespace()))

    assert result.answer == "answer to What changed?"
    assert any("Conversation history could not be loaded" in c for c in result.caveats)
    assert engine.calls == [("What changed?", None, "")]


@pytest.mark.parametrize(
    ("runner", "request_type"),
    [
        (_run_conversation_answer, AnswerRequest),
        (_run_v2_answer, AnswerV2Request),
    ],
)
def test_memory_initialization_failure_is_visible_without_blocking_answer(
    monkeypatch,
    runner,
    request_type,
):
    def fail_memory(_app):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(answer_api, "_get_memory", fail_memory)
    engine = RecordingEngine()
    request = request_type(
        question="What changed?",
        conversation_id="broken-memory-init",
    )

    result = runner(request, engine, SimpleNamespace(state=SimpleNamespace()))

    assert result.answer == "answer to What changed?"
    assert any("Conversation history could not be loaded" in c for c in result.caveats)
    assert engine.calls == [("What changed?", None, "")]


class InMemory:
    def __init__(self):
        self.messages = []

    def get_context(self, conversation_id):
        return "\n".join(
            f"{role}: {content}" for role, content in self.messages
        )

    def add_message(self, conversation_id, role, content):
        self.messages.append((role, content))

    def compact(self, conversation_id, llm):
        return False


def test_memory_context_is_shared_when_conversation_switches_endpoints():
    memory = InMemory()
    app = SimpleNamespace(
        state=SimpleNamespace(conversation_memory=memory),
    )
    engine = RecordingEngine()

    _run_conversation_answer(
        AnswerRequest(question="First turn", conversation_id="shared-chat"),
        engine,
        app,
    )
    _run_v2_answer(
        AnswerV2Request(question="And the next?", conversation_id="shared-chat"),
        engine,
        app,
    )

    assert "user: First turn" in engine.calls[1][2]
    assert "assistant: answer to First turn" in engine.calls[1][2]

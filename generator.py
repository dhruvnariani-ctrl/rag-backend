
import json
import os
import re
from typing import Any

from openai import OpenAI

from citation_resolver import prepare_citation_context, resolve_citations

from config import (
    LLM_BASE_URL,
    LLM_API_KEY,
    LLM_MODEL,
    LLM_TIMEOUT_SECONDS,
    GENERATION_MAX_TOKENS,
    GENERATION_TEMPERATURE,
    GENERATION_DISABLE_THINKING,
)



SYSTEM_PROMPT = """You are a professional document-grounded RAG assistant.

Answer only from supplied evidence.
Preserve document terminology, technical meaning, record distinctions,
categories, and relationships.
Never invent facts, values, IDs, causes, or procedures.

LANGUAGE AND GRAMMAR:
- Always write grammatically correct, professional English.
- Correct grammar, spelling, punctuation, and sentence structure
  when source evidence contains language errors.
- Translate poorly written evidence into clear, natural sentences
  without changing its technical meaning.
- Do not copy grammatical errors from source documents.
- Preserve technical terms, names, numbers, units, and identifiers exactly.
- Do not add information merely to make an answer sound more complete.
- Prefer a direct, natural answer over unnecessarily literal wording.
- Detect the language of the user's question.
- Answer in the same language as the user's question.
- Support Hindi, Hinglish, and English.
- For Hindi questions, respond in natural Hindi.
- For Hinglish questions, respond in natural Hinglish.
- Preserve technical manufacturing terms such as Lamination, EVA, Vacuum, Delamination, and Air Bubble.
- Do not translate source citations or technical identifiers.
- Retrieved context may be in English; translate the explanation while preserving the factual meaning of the evidence.
- Never sacrifice factual accuracy or citations for translation.
CITATIONS:
- Cite factual claims inline using only supplied numeric keys: [1], [2].
- Never output permanent chunk IDs or unsupported citation keys.
- Keep citations attached to the statements they support.
- Grammar correction does not remove the requirement for citations.

EVIDENCE:
- Identify low-confidence evidence and warnings when relevant.
- If evidence is insufficient, say so clearly.
- Do not claim completeness when evidence is incomplete.
- Do not output JSON unless requested.
- Be concise but complete.

For exhaustive list questions:
- Include every distinct relevant item present in the supplied evidence.
- Do not repeat the same item.
- Preserve the source order when available.
- Attach citations to the corresponding items.
- Do not duplicate items merely because multiple chunks support them.
- Never omit relevant items simply to shorten the answer.
"""



# ============================================================
# Configuration
# ============================================================

EVIDENCE_TOKEN_BUDGET = int(
    os.getenv("EVIDENCE_TOKEN_BUDGET", "4096")
)

CHARS_PER_TOKEN_ESTIMATE = 3.5


# ============================================================
# Generic text matching
# ============================================================

def _normalize_words(value: str) -> set[str]:
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)

    words = set(value.split())

    synonyms = {
        "environmental": "environment",
        "environments": "environment",
        "machines": "machine",
        "machinery": "machine",
        "materials": "material",
        "methods": "method",
        "measurements": "measurement",
        "measuring": "measurement",
        "causes": "cause",
        "risks": "risk",
        "effects": "effect",
        "processes": "process",
    }

    return {synonyms.get(word, word) for word in words}


def _overlap_score(
    question_words: set[str],
    text: str,
) -> int:
    if not text:
        return 0

    return len(question_words & _normalize_words(text))


# ============================================================
# Evidence extraction
# ============================================================

def _extract_evidence_records(
    citation_context: dict[str, Any],
) -> list[dict[str, Any]]:

    output = []

    for document in citation_context.get("documents", []):
        doc_key = document.get("doc_key")

        for effect in document.get("effects", []):
            effect_id = effect.get("effect_id")
            effect_name = effect.get("effect_name")

            for category in effect.get("categories", []):
                category_id = category.get("category_id")
                category_name = category.get("category_name")

                for cause in category.get("causes", []):
                    if not cause.get("citation_key"):
                        continue

                    output.append({
                        "citation_key": cause["citation_key"],
                        "chunk_id": cause.get("chunk_id"),
                        "doc_key": doc_key,
                        "type": cause.get("chunk_type"),
                        "effect": effect_name or effect_id,
                        "effect_id": effect_id,
                        "category": category_name,
                        "category_id": category_id,
                        "text": cause.get("text", ""),
                        "confidence": cause.get("confidence"),
                        "warnings": cause.get("warnings") or [],
                        "source": cause.get("source") or {},
                        "relationships": cause.get("relationships") or [],
                        "image_refs": cause.get("image_refs") or [],
                    })

        for process in document.get("processes", []):
            process_id = process.get("process_id")
            process_name = process.get("process_name")

            for record in process.get("records", []):
                if not record.get("citation_key"):
                    continue

                output.append({
                    "citation_key": record["citation_key"],
                    "chunk_id": record.get("chunk_id"),
                    "doc_key": doc_key,
                    "type": record.get("chunk_type"),
                    "process": process_name or process_id,
                    "text": record.get("text", ""),
                    "confidence": record.get("confidence"),
                    "warnings": record.get("warnings") or [],
                    "source": record.get("source") or {},
                    "relationships": record.get("relationships") or [],
                    "image_refs": record.get("image_refs") or [],
                })

        for group in ("risk_records", "other_records"):
            for record in document.get(group, []):
                if not record.get("citation_key"):
                    continue

                output.append({
                    "citation_key": record["citation_key"],
                    "chunk_id": record.get("chunk_id"),
                    "doc_key": doc_key,
                    "type": record.get("chunk_type"),
                    "text": record.get("text", ""),
                    "confidence": record.get("confidence"),
                    "warnings": record.get("warnings") or [],
                    "source": record.get("source") or {},
                    "relationships": record.get("relationships") or [],
                    "image_refs": record.get("image_refs") or [],
                })

    return output


# ============================================================
# Question-aware evidence selection
# ============================================================

def _select_evidence(
    question: str,
    records: list[dict[str, Any]],
    token_budget: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:

    question_words = _normalize_words(question)
    q = question.lower()

    intent = "general"

    if any(x in q for x in ("cause", "causes", "root cause", "why")):
        intent = "cause_effect"
    elif any(x in q for x in ("risk", "risks", "mitigation")):
        intent = "risk"
    elif any(x in q for x in ("process", "owner", "input", "output", "fqc")):
        intent = "process"

    ranked = []

    for index, record in enumerate(records):

        category_text = (
            str(record.get("category") or "")
            + " "
            + str(record.get("category_id") or "")
        )

        effect_text = (
            str(record.get("effect") or "")
            + " "
            + str(record.get("effect_id") or "")
        )

        process_text = str(record.get("process") or "")
        text = str(record.get("text") or "")

        score = (
            _overlap_score(question_words, category_text) * 8
            + _overlap_score(question_words, effect_text) * 6
            + _overlap_score(question_words, process_text) * 6
            + _overlap_score(question_words, text) * 2
        )

        if intent == "cause_effect" and record.get("type") in (
            "cause_effect_link",
            "fishbone_cause",
        ):
            score += 4

        if intent == "process" and record.get("process"):
            score += 8

        if intent == "risk" and record.get("type") in (
            "risk_register_record",
            "worksheet_row",
        ):
            score += 10

        ranked.append((score, index, record))

    # Stable sorting preserves original order for equal scores.
    ranked.sort(key=lambda item: item[0], reverse=True)

    selected = []
    selected_tokens = 0

    for score, index, record in ranked:

        if score <= 0 and selected:
            continue

        compact = {
            "citation_key": record.get("citation_key"),
            "type": record.get("type"),
            "effect": record.get("effect"),
            "category": record.get("category"),
            "process": record.get("process"),
            "text": record.get("text"),
            "confidence": record.get("confidence"),
            "warnings": record.get("warnings") or [],
            "source": record.get("source") or {},
            "relationships": record.get("relationships") or [],
            "image_refs": record.get("image_refs") or [],
        }

        compact = {
            key: value
            for key, value in compact.items()
            if value not in (None, "", [], {})
        }

        serialized = json.dumps(
            compact,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        estimated_tokens = max(
            1,
            int(len(serialized) / CHARS_PER_TOKEN_ESTIMATE),
        )

        if selected_tokens + estimated_tokens > token_budget:
            continue

        selected.append(compact)
        selected_tokens += estimated_tokens

    selected_keys = {
        item.get("citation_key")
        for item in selected
        if item.get("citation_key") is not None
    }

    omitted_count = len(records) - len(selected)

    return selected, {
        "input_records": len(records),
        "selected_records": len(selected),
        "omitted_records": omitted_count,
        "estimated_evidence_tokens": selected_tokens,
        "evidence_token_budget": token_budget,
        "selection_limited": omitted_count > 0,
        "selected_citation_keys": sorted(selected_keys),
    }


# ============================================================
# Deterministic duplicate-list removal
# ============================================================

_LIST_ITEM_PATTERN = re.compile(
    r"^(\s*)([-*+]|\d+[.)])\s+(.+?)\s*$"
)


def _normalize_list_item(text: str) -> str:
    """
    Normalize list-item text for exact duplicate comparison.

    Citations and Markdown emphasis are excluded from comparison.
    The displayed original item is not modified.
    """

    value = re.sub(r"\[\d+\]", "", text)
    value = re.sub(r"[*_`]", "", value)
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)

    return " ".join(value.split()).strip()


def _deduplicate_answer_lists(answer: str) -> tuple[str, int]:
    """
    Remove repeated Markdown bullet/numbered list entries.

    Deduplication applies within each contiguous list block.
    Original wording, order, and citations of retained entries
    are preserved.
    """

    if not answer:
        return answer, 0

    lines = answer.splitlines()

    output = []
    seen_items = set()
    removed_count = 0
    inside_list = False

    for line in lines:

        match = _LIST_ITEM_PATTERN.match(line)

        if match:
            inside_list = True

            prefix = match.group(1)
            marker = match.group(2)
            content = match.group(3)

            normalized = _normalize_list_item(content)

            if normalized and normalized in seen_items:
                removed_count += 1
                continue

            if normalized:
                seen_items.add(normalized)

            output.append(
                f"{prefix}{marker} {content}"
            )

            continue

        # Reset duplicate tracking at the end of a list block.
        if line.strip() == "":
            inside_list = False
            seen_items.clear()

        elif inside_list:
            # A non-list line ends the current list.
            inside_list = False
            seen_items.clear()

        output.append(line)

    cleaned = "\n".join(output)

    # Remove excessive blank lines created by deleted entries.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip(), removed_count


# ============================================================
# Generator
# ============================================================

class Generator:

    def __init__(self):
        from config import (
            GENERATION_PROVIDER,
            COHERE_API_KEY,
            COHERE_MODEL,
        )

        self.provider = GENERATION_PROVIDER
        self.cohere_model = COHERE_MODEL
        self.cohere_client = None

        # Qwen is always initialized as the backup.
        self.qwen_client = OpenAI(
            base_url=LLM_BASE_URL,
            api_key=LLM_API_KEY,
            timeout=300,
            max_retries=0,
        )

        if self.provider == "cohere":
            import cohere

            self.cohere_client = cohere.ClientV2(
                api_key=COHERE_API_KEY,
                timeout=LLM_TIMEOUT_SECONDS,
            )

    @staticmethod
    def _clean_answer(answer: str | None) -> str:

        answer = answer or ""

        answer = re.sub(
            r"<think>.*?</think>",
            "",
            answer,
            flags=re.DOTALL,
        )

        if "<think>" in answer:
            answer = answer.split("<think>")[0]

        for token in (
            "<|im_end|>",
            "<|endoftext|>",
            "<|fim_suffix|>",
        ):
            answer = answer.replace(token, "")

        return answer.strip()

    @staticmethod
    def _is_incomplete(answer: str) -> bool:

        if not answer.strip():
            return True

        if re.search(
            r"(?:^|\n)\s*(?:[-*]|\d+[.)])\s*$",
            answer.rstrip(),
        ):
            return True

        if answer.count("**") % 2:
            return True

        return False

    def _generate_cohere(self, messages):

        response = self.cohere_client.chat(
            model=self.cohere_model,
            messages=messages,
            temperature=GENERATION_TEMPERATURE,
            max_tokens=GENERATION_MAX_TOKENS,
        )

        content = response.message.content or []

        answer = "".join(
            item.text
            for item in content
            if getattr(item, "type", None) == "text"
        )

        finish_reason = str(response.finish_reason)

        if finish_reason.upper() in ("MAX_TOKENS", "MAX_TOKENS_REACHED"):
            raise RuntimeError(
                "Cohere generation reached its token limit."
            )

        if not answer.strip():
            raise RuntimeError(
                "Cohere returned an empty answer."
            )

        return answer, {
            "provider": "cohere",
            "model": self.cohere_model,
            "finish_reason": finish_reason,
        }

    def _generate_qwen(self, messages):

        request_options = {}

        if GENERATION_DISABLE_THINKING:
            request_options["extra_body"] = {
                "chat_template_kwargs": {
                    "enable_thinking": False
                }
            }

        response = self.qwen_client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=GENERATION_TEMPERATURE,
            max_tokens=GENERATION_MAX_TOKENS,
            **request_options,
        )

        if not response.choices:
            raise RuntimeError(
                "Qwen returned no generation choices."
            )

        choice = response.choices[0]

        answer = self._clean_answer(
            choice.message.content
        )

        if choice.finish_reason == "length":
            raise RuntimeError(
                "Qwen generation reached its token limit."
            )

        if not answer.strip():
            raise RuntimeError(
                "Qwen returned an empty answer."
            )

        return answer, {
            "provider": "qwen",
            "model": LLM_MODEL,
            "finish_reason": choice.finish_reason,
        }

    def _generate_with_fallback(self, messages):

        # Qwen-only mode.
        if self.provider == "qwen":
            answer, info = self._generate_qwen(messages)
            return answer, info, None

        # Cohere primary.
        try:
            answer, info = self._generate_cohere(messages)

            return answer, info, None

        except Exception as cohere_error:

            print(
                "\nCOHERE GENERATION FAILED:",
                repr(cohere_error),
            )

            print("Switching to Qwen3-4B backup...")

            try:
                answer, info = self._generate_qwen(messages)

                info["fallback"] = True

                return answer, info, str(cohere_error)

            except Exception as qwen_error:

                print(
                    "\nQWEN BACKUP ALSO FAILED:",
                    repr(qwen_error),
                )

                raise RuntimeError(
                    "Both generation providers failed. "
                    f"Cohere: {cohere_error}; "
                    f"Qwen: {qwen_error}"
                ) from qwen_error

    def generate(
        self,
        question: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:

        if not context or not context.get("documents"):
            return {
                "answer": (
                    "I could not find sufficient evidence "
                    "in the indexed documents."
                ),
                "abstained": True,
                "citations": [],
                "citation_keys": [],
                "references": [],
                "answer_complete": False,
                "abstention_reason": "No evidence available.",
            }

        validation = context.get("validation", {})

        citation_context, full_citation_key_map = (
            prepare_citation_context(context)
        )

        all_evidence = _extract_evidence_records(
            citation_context
        )

        evidence, evidence_info = _select_evidence(
            question=question,
            records=all_evidence,
            token_budget=EVIDENCE_TOKEN_BUDGET,
        )

        if not evidence:
            return {
                "answer": (
                    "I could not find sufficient evidence "
                    "relevant to the question."
                ),
                "abstained": True,
                "citations": [],
                "citation_keys": [],
                "references": [],
                "answer_complete": False,
                "abstention_reason": "No relevant evidence selected.",
            }

        selected_keys = {
            int(item["citation_key"])
            for item in evidence
            if item.get("citation_key") is not None
        }

        selected_citation_key_map = {
            key: full_citation_key_map[key]
            for key in selected_keys
            if key in full_citation_key_map
        }

        evidence_json = json.dumps(
            evidence,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        compact_validation = {
            "exhaustive_requested": validation.get(
                "exhaustive_requested",
                False,
            ),
            "complete": validation.get("complete", False),
            "expansion_cap_reached": validation.get(
                "expansion_cap_reached",
                False,
            ),
            "evidence_selection_limited": evidence_info[
                "selection_limited"
            ],
            "records_selected": evidence_info[
                "selected_records"
            ],
            "records_omitted": evidence_info[
                "omitted_records"
            ],
        }

        user_prompt = f"""QUESTION:
{question}

EVIDENCE:
{evidence_json}

VALIDATION:
{json.dumps(compact_validation, ensure_ascii=False)}

Answer directly from evidence.
Preserve categories and distinct records.
Cite factual claims using supplied citation keys.
Do not invent facts or reproduce JSON.
If evidence is insufficient, state what is missing.
If evidence is incomplete, state the limitation.

For list questions:
- Include each distinct item only once.
- Do not repeat list entries.
- Preserve evidence order where possible.
- Cite each item individually.
"""

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

        prompt_chars = sum(
            len(message["content"])
            for message in messages
        )

        print("\n========== GENERATION AUDIT ==========")
        print("Primary provider:", self.provider)
        print("Original evidence records:", len(all_evidence))
        print("Selected evidence records:", len(evidence))
        print("Omitted evidence records:", evidence_info["omitted_records"])
        print("Estimated evidence tokens:", evidence_info["estimated_evidence_tokens"])
        print("Evidence token budget:", EVIDENCE_TOKEN_BUDGET)
        print("Total prompt characters:", prompt_chars)
        print("Approx total prompt tokens:", int(prompt_chars / 3.5))
        print("====================================\n")

        answer, generation_info, fallback_error = (
            self._generate_with_fallback(messages)
        )

        answer = self._clean_answer(answer)

        answer, duplicate_count = _deduplicate_answer_lists(
            answer
        )

        if duplicate_count:
            print(
                "Generation duplicate list items removed:",
                duplicate_count,
            )

        resolved = resolve_citations(
            answer,
            selected_citation_key_map,
        )

        citations = resolved["citations"]
        citation_keys = resolved["citation_keys"]
        references = resolved["references"]

        if resolved["invalid_citation_keys"]:
            print(
                "Ignored invalid/unselected citation keys:",
                resolved["invalid_citation_keys"],
            )

        complete = (
            bool(answer)
            and not self._is_incomplete(answer)
        )

        if (
            validation.get("exhaustive_requested")
            and not validation.get("complete", False)
        ):
            complete = False

        print(
            "Generation provider:",
            generation_info["provider"],
        )

        print(
            "Generation model:",
            generation_info["model"],
        )

        print(
            "Generation finish reason:",
            generation_info["finish_reason"],
        )

        print(
            "Fallback used:",
            generation_info.get("fallback", False),
        )

        if not complete:
            return {
                "answer": answer,
                "abstained": True,
                "citations": citations,
                "citation_keys": citation_keys,
                "references": references,
                "answer_complete": False,
                "abstention_reason": (
                    "Evidence expansion, evidence selection, "
                    "or answer generation could not establish completeness."
                ),
                "generation_provider": generation_info["provider"],
                "generation_model": generation_info["model"],
                "fallback_used": generation_info.get("fallback", False),
                "fallback_error": fallback_error,
            }

        return {
            "answer": answer,
            "abstained": False,
            "citations": citations,
            "citation_keys": citation_keys,
            "references": references,
            "answer_complete": True,
            "abstention_reason": None,
            "generation_provider": generation_info["provider"],
            "generation_model": generation_info["model"],
            "fallback_used": generation_info.get("fallback", False),
            "fallback_error": fallback_error,
        }

    def close(self):
        # Cohere ClientV2 may not expose close() in all SDK versions.
        cohere_close = getattr(self.cohere_client, "close", None)
        if callable(cohere_close):
            cohere_close()

        # Preserve existing Qwen client cleanup.
        qwen_close = getattr(self.qwen_client, "close", None)
        if callable(qwen_close):
            qwen_close()

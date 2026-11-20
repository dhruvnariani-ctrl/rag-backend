
"""Cohere primary + local Qwen fallback generation client."""

from __future__ import annotations

import logging
import re
from typing import NamedTuple

logger = logging.getLogger(__name__)

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_DANGLING_LIST_MARKER = re.compile(
    r"(?:^|\n)\s*(?:[-*]|\d+[.)])\s*$"
)


class CompletionResult(NamedTuple):
    text: str
    finish_reason: str | None


def clean_answer(text: str | None) -> str:
    return _THINK.sub("", text or "").strip()


def is_incomplete(text: str, finish_reason: str | None) -> bool:
    if finish_reason in ("length", "MAX_TOKENS"):
        return True

    answer = clean_answer(text)

    if not answer:
        return True

    if _DANGLING_LIST_MARKER.search(answer.rstrip()):
        return True

    if answer.count("**") % 2:
        return True

    return False


class LLMClient:
    def __init__(
        self,
        provider: str,
        cohere_api_key: str,
        cohere_model: str,
        qwen_base_url: str,
        qwen_api_key: str,
        qwen_model: str,
        max_tokens: int,
        temperature: float,
        disable_thinking: bool = True,
        timeout: float = 600.0,
    ):
        from openai import OpenAI
        import cohere

        self.provider = provider.lower()
        self.cohere_model = cohere_model
        self.qwen_model = qwen_model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.disable_thinking = disable_thinking

        self.cohere_client = (
            cohere.ClientV2(api_key=cohere_api_key)
            if cohere_api_key
            else None
        )

        self.qwen_client = OpenAI(
            base_url=qwen_base_url,
            api_key=qwen_api_key,
            timeout=timeout,
            max_retries=1,
        )

    @classmethod
    def from_config(cls) -> "LLMClient":
        import config

        return cls(
            provider=config.GENERATION_PROVIDER,
            cohere_api_key=config.COHERE_API_KEY,
            cohere_model=config.COHERE_MODEL,
            qwen_base_url=config.LLM_BASE_URL,
            qwen_api_key=config.LLM_API_KEY,
            qwen_model=config.LLM_MODEL,
            max_tokens=config.GENERATION_MAX_TOKENS,
            temperature=config.GENERATION_TEMPERATURE,
            disable_thinking=config.GENERATION_DISABLE_THINKING,
            timeout=config.LLM_TIMEOUT_SECONDS,
        )

    def _complete_cohere(
        self, system: str, user: str
    ) -> CompletionResult:
        if self.cohere_client is None:
            raise RuntimeError("COHERE_API_KEY is missing")

        response = self.cohere_client.chat(
            model=self.cohere_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )

        parts = response.message.content or []
        text = "".join(
            part.text
            for part in parts
            if getattr(part, "text", None)
        )

        finish_reason = getattr(response, "finish_reason", None)

        return CompletionResult(
            text=clean_answer(text),
            finish_reason=finish_reason,
        )

    def _complete_qwen(self, system: str, user: str) -> CompletionResult:
        import openai

        extra = {}
        is_gemini = "googleapis.com" in str(self.qwen_client.base_url)

        if self.disable_thinking and not is_gemini:
            extra["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False}
            }

        try:
            response = self.qwen_client.chat.completions.create(
                model=self.qwen_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                **extra,
            )
        except openai.BadRequestError as e:
            logger.error(
                "LLM 400 | base_url=%s model=%s body=%s",
                self.qwen_client.base_url,
                self.qwen_model,
                e.response.text,
            )
            raise

        choice = response.choices[0]
        return CompletionResult(
            text=clean_answer(choice.message.content),
            finish_reason=choice.finish_reason,
        )


    def complete(self, system: str, user: str) -> CompletionResult:
        errors = []

        if self.provider == "cohere":
            try:
                result = self._complete_cohere(system, user)

                if not result.text:
                    raise RuntimeError("Cohere returned empty output")

                logger.info("Generation completed using Cohere")
                return result

            except Exception as exc:
                logger.exception(
                    "Cohere generation failed; falling back to Qwen"
                )
                errors.append(f"Cohere: {exc}")

        try:
            result = self._complete_qwen(system, user)

            if not result.text:
                raise RuntimeError("Qwen returned empty output")

            logger.info("Generation completed using local Qwen")
            return result

        except Exception as exc:
            logger.exception("Qwen generation failed")
            errors.append(f"Qwen: {exc}")

        raise RuntimeError(
            "All generation providers failed. "
            + " | ".join(errors)
        )

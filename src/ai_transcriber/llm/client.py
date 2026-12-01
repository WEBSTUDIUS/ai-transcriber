import os
from typing import Callable

import httpx
from openai import APITimeoutError, OpenAI

from ai_transcriber.config import DEFAULT_LMSTUDIO_BASE_URL, LLAMA_CTX
from ai_transcriber.llm.prompts import (
    CALL_SUMMARY_PROMPT,
    CHUNK_SUMMARY_PROMPT,
    MEETING_SUMMARY_PROMPT,
)

# Estimates used to size transcript chunks before sending them to the model.
CHARS_PER_TOKEN = 2.5
RESERVED_OUTPUT_TOKENS = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "2000"))
CHUNK_OUTPUT_TOKENS = int(os.getenv("LLM_CHUNK_OUTPUT_TOKENS", "1000"))
TEMPLATE_OVERHEAD_TOKENS = 300
MIN_CHUNK_CHARS = 1000


class SummaryOutputLimit(ValueError):
    """The model stopped before completing the summary."""


def _chunk_output_budget(context: int) -> int:
    # Allow two intermediate summaries plus a retry of the merge to fit.
    return min(CHUNK_OUTPUT_TOKENS, max(1, (context - TEMPLATE_OVERHEAD_TOKENS) // 6))


def split_transcript(text: str, max_chars: int) -> list[str]:
    """Split text into chunks of at most ``max_chars``, preferring line boundaries."""
    if max_chars <= 0:
        raise ValueError("Chunk size must be positive")
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in text.split("\n"):
        while len(line) > max_chars:
            if current:
                chunks.append("\n".join(current))
                current = []
                current_len = 0
            chunks.append(line[:max_chars])
            line = line[max_chars:]

        if current and current_len + len(line) + 1 > max_chars:
            chunks.append("\n".join(current))
            current = []
            current_len = 0

        current.append(line)
        current_len += len(line) + 1

    if current:
        chunks.append("\n".join(current))

    return chunks


class LMStudioClient:

    def __init__(
            self,
            base_url: str = DEFAULT_LMSTUDIO_BASE_URL,
            model: str | None = None,
            api_key: str | None = None,
            context_tokens: int = LLAMA_CTX,
    ):

        self.context_tokens = context_tokens
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "lm-studio")
        self.client = OpenAI(
            base_url=base_url,
            api_key=self.api_key,
        )

        self.model = model

    def list_models(self, timeout: float = 3) -> list[str]:
        """
        List model ids served by the OpenAI-compatible endpoint.

        Raises on connection / HTTP errors so callers can detect
        that the LLM server is not reachable.
        """
        url = f"{str(self.client.base_url).rstrip('/')}/models"
        with httpx.Client(timeout=timeout) as client:
            response = client.get(url, headers={"Authorization": f"Bearer {self.api_key}"})
            response.raise_for_status()
        payload = response.json()
        return [
            item.get("id")
            for item in payload.get("data", [])
            if isinstance(item, dict) and item.get("id")
        ]

    def summarize(
            self,
            text: str,
            prompt_type: str,
            custom_prompt: str | None = None,
        *,
        ctx_tokens: int | None = None,
        fit_report_to_context: bool = False,
    ) -> str:

        if self.model is None:
            models = self.client.models.list()
            if not getattr(models, "data", None):
                raise ValueError("No models available from LM Studio")
            self.model = models.data[0].id

        if custom_prompt:
            prompt = custom_prompt.replace("{text}", text)
        elif prompt_type == "chunk":
            prompt = CHUNK_SUMMARY_PROMPT.format(text=text)
        elif prompt_type == "call":
            prompt = CALL_SUMMARY_PROMPT.format(text=text)
        else:
            prompt = MEETING_SUMMARY_PROMPT.format(text=text)

        messages = [
            {"role": "system", "content": "Ты анализируешь рабочие встречи."},
            {"role": "user", "content": prompt},
        ]
        context = ctx_tokens or self.context_tokens
        initial_budget = (
            _chunk_output_budget(context) if prompt_type == "chunk" else RESERVED_OUTPUT_TOKENS
        )
        if fit_report_to_context:
            estimated_prompt_tokens = int(
                sum(len(message["content"]) for message in messages) / CHARS_PER_TOKEN
            )
            initial_budget = max(
                initial_budget,
                context - estimated_prompt_tokens - TEMPLATE_OVERHEAD_TOKENS,
            )
        output_budget = initial_budget
        client = self.client.with_options(max_retries=0) if fit_report_to_context else self.client
        for attempt in range(2):
            response = client.chat.completions.create(
                model=self.model,
                temperature=0.2,
                max_tokens=output_budget,
                stream=False,
                messages=messages,
            )
            if not getattr(response, "choices", None):
                raise ValueError("LLM returned no completion choices")
            choice = response.choices[0]
            if choice.finish_reason != "length" or attempt == 1:
                break

            prompt_tokens = getattr(getattr(response, "usage", None), "prompt_tokens", None)
            if not isinstance(prompt_tokens, int) or prompt_tokens <= 0:
                prompt_tokens = int(sum(len(message["content"]) for message in messages) / CHARS_PER_TOKEN)
            retry_budget = context - prompt_tokens - 32
            if not fit_report_to_context:
                retry_budget = min(2 * initial_budget, retry_budget)
            if retry_budget <= output_budget:
                break
            output_budget = retry_budget

        if choice.finish_reason == "length":
            stage = "Intermediate summary" if prompt_type == "chunk" else "Final summary"
            raise SummaryOutputLimit(
                f"{stage} reached the output token limit "
                f"({output_budget} tokens). Request a more concise summary "
                "or increase the model context and output budget."
            )
        content = getattr(getattr(choice, "message", None), "content", None)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("LLM returned an empty summary")
        return content

    def _summarize_chunk(self, text: str, context: int) -> list[str]:
        try:
            return [self.summarize(text, prompt_type="chunk", ctx_tokens=context)]
        except SummaryOutputLimit:
            if len(text) <= MIN_CHUNK_CHARS:
                raise

        # Keep both halves in order. A truncated answer never enters the merge.
        return [
            summary
            for part in split_transcript(text, len(text) // 2)
            if part.strip()
            for summary in self._summarize_chunk(part, context)
        ]

    def summarize_long(
        self,
        text: str,
        prompt_type: str,
        custom_prompt: str | None = None,
        ctx_tokens: int | None = None,
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> str:
        """
        Summarize a transcript of any length.

        Short texts are summarized in a single call. Long texts are split
        into chunks that fit the context window, each chunk is condensed,
        then the condensations are merged recursively and finally turned
        into the requested report.
        """
        ctx = ctx_tokens or self.context_tokens
        budget_tokens = ctx - RESERVED_OUTPUT_TOKENS - TEMPLATE_OVERHEAD_TOKENS
        budget_chars = int(max(budget_tokens, 1000) * CHARS_PER_TOKEN)

        if len(text) <= budget_chars:
            try:
                return self.summarize(
                    text,
                    prompt_type=prompt_type,
                    custom_prompt=custom_prompt,
                    ctx_tokens=ctx,
                )
            except SummaryOutputLimit:
                if len(text) <= MIN_CHUNK_CHARS:
                    raise

        # Leave room to retry intermediate summaries with a larger response.
        chunk_output = _chunk_output_budget(ctx)
        chunk_budget_tokens = ctx - 2 * chunk_output - TEMPLATE_OVERHEAD_TOKENS
        chunk_budget_chars = int(max(chunk_budget_tokens, 1000) * CHARS_PER_TOKEN)
        # Timestamped transcripts can tokenize more densely than ordinary prose.
        map_chars = min(budget_chars, chunk_budget_chars, int(ctx * CHARS_PER_TOKEN / 2))
        chunks = split_transcript(text, map_chars)
        total = len(chunks)
        if on_progress:
            on_progress(0, total, "map")

        summaries: list[str] = []
        for index, chunk in enumerate(chunks, start=1):
            if on_progress:
                on_progress(index, total, "map")
            if chunk.strip():
                summaries.extend(self._summarize_chunk(chunk, ctx))

        est_summary_chars = max(1, int(chunk_output * CHARS_PER_TOKEN))
        # group_size минимум 2: при group_size=1 reduce не уменьшает
        # число саммари и while len>1 крутится вечно.
        group_size = max(2, min(budget_chars, chunk_budget_chars) // (2 * est_summary_chars))

        while len(summaries) > 1 and len("\n\n".join(summaries)) > map_chars:
            groups = [
                summaries[i:i + group_size]
                for i in range(0, len(summaries), group_size)
            ]
            # Если группировка не уменьшает число элементов — выходим,
            # иначе бесконечный цикл на маленьком ctx.
            if len(groups) >= len(summaries):
                break
            merged: list[str] = []
            for index, group in enumerate(groups, start=1):
                if on_progress:
                    on_progress(index, len(groups), "reduce")
                combined = "\n\n".join(group)
                try:
                    merged.append(self.summarize(combined, prompt_type="chunk", ctx_tokens=ctx))
                except SummaryOutputLimit:
                    merged.extend(group)
            # Страховка: если merge не уменьшил число — выходим.
            if len(merged) >= len(summaries):
                summaries = merged
                break
            summaries = merged

        if on_progress:
            on_progress(1, 1, "final")
        notes = "\n\n".join(summaries)
        if len(notes) <= map_chars:
            try:
                return self._render_report(notes, prompt_type, custom_prompt, ctx)
            except (SummaryOutputLimit, APITimeoutError):
                pass

        # Preserve every completed note if a single report exceeds the budget.
        return "# Саммари по частям\n\n" + "\n\n".join(
            f"## Часть {index}\n\n{summary}"
            for index, summary in enumerate(summaries, start=1)
        )

    def _render_report(
        self, notes: str, prompt_type: str, custom_prompt: str | None, context: int,
    ) -> str:
        template = custom_prompt or (
            CALL_SUMMARY_PROMPT if prompt_type == "call" else MEETING_SUMMARY_PROMPT
        )

        concise = template + (
            "\n\nУмести весь отчёт в короткий ответ. Сохрани структуру и факты. "
            "Пиши телеграфным стилем, по одной короткой строке на пункт. "
            "Убирай повторы, цитаты, вводные фразы и пояснения, которые не меняют смысла. "
            "Никаких рассуждений перед отчётом."
        )
        return self.summarize(
            notes, prompt_type=prompt_type, custom_prompt=concise, ctx_tokens=context,
            fit_report_to_context=True,
        )

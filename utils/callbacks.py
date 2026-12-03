"""
utils/callbacks.py

LangChain callback handler that accumulates token usage and estimated USD cost
across multiple LLM calls within a single agent run.

Attach one TokenCostCallback instance to a run and read .summary when the
run completes.
"""

from __future__ import annotations

import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from utils.cost_estimator import estimate_cost


class TokenCostCallback(BaseCallbackHandler):
    """
    Accumulates token usage and estimated USD cost across LLM calls.

    Thread-safe for sequential use within an async event loop.  Do not share
    one instance across concurrent LLM calls unless you accept approximate
    counts (the adds are atomic for CPython's GIL, but ordering is not
    guaranteed under true parallelism).
    """

    def __init__(self) -> None:
        super().__init__()
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_cost_usd: float = 0.0
        self._call_start_times: dict[str, float] = {}

    # ── LangChain hook overrides ──────────────────────────────────────────────

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._call_start_times[str(run_id)] = time.perf_counter()

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._call_start_times.pop(str(run_id), None)
        input_tokens, output_tokens = self._extract_token_counts(response)
        model = self._extract_model_name(response, kwargs)

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_cost_usd += estimate_cost(model, input_tokens, output_tokens)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        # Ensure start time is cleaned up even on error
        self._call_start_times.pop(str(run_id), None)

    # ── Public API ────────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Reset all counters — useful when reusing an instance across runs."""
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0
        self._call_start_times.clear()

    @property
    def summary(self) -> dict[str, Any]:
        """Return a snapshot of accumulated usage metrics."""
        return {
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
        }

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _extract_token_counts(response: LLMResult) -> tuple[int, int]:
        """
        Extract (input_tokens, output_tokens) from an LLMResult.

        Handles common response shapes:
          • Standard: llm_output["token_usage"] or llm_output["usage"]
          • Fallback: generation-level generation_info (some older adapters)
        """
        usage: dict[str, Any] = {}

        # Primary: OpenAI / most providers
        if response.llm_output:
            usage = (
                response.llm_output.get("token_usage")
                or response.llm_output.get("usage")
                or response.llm_output.get("usage_metadata")
                or {}
            )

        # Fallback: check generation-level metadata / message metadata
        if not usage and response.generations:
            for gen_list in response.generations:
                for gen in gen_list:
                    # LangChain Google GenAI / VertexAI attaches usage_metadata on gen.message
                    if hasattr(gen, "message") and hasattr(gen.message, "usage_metadata"):
                        usage = gen.message.usage_metadata or {}
                        if usage:
                            break
                    if hasattr(gen, "generation_info") and gen.generation_info:
                        usage = (
                            gen.generation_info.get("usage_metadata")
                            or gen.generation_info.get("usage")
                            or {}
                        )
                        if usage:
                            break
                if usage:
                    break

        # Standard prompt/completion keys + Gemini prompt_token_count / candidates_token_count
        input_tokens = (
            usage.get("prompt_tokens")
            or usage.get("input_tokens")
            or usage.get("prompt_token_count")
            or 0
        )
        output_tokens = (
            usage.get("completion_tokens")
            or usage.get("output_tokens")
            or usage.get("candidates_token_count")
            or 0
        )

        return int(input_tokens), int(output_tokens)

    @staticmethod
    def _extract_model_name(response: LLMResult, kwargs: dict[str, Any]) -> str:
        """Best-effort model name extraction for cost lookup."""
        from config.settings import settings

        if response.llm_output:
            name = response.llm_output.get("model_name") or response.llm_output.get("model", "")
            if name:
                return name

        if response.generations:
            for gen_list in response.generations:
                for gen in gen_list:
                    if hasattr(gen, "generation_info") and gen.generation_info:
                        name = gen.generation_info.get("model_name", "")
                        if name:
                            return name
                    if hasattr(gen, "message") and hasattr(gen.message, "response_metadata"):
                        name = gen.message.response_metadata.get("model_name", "")
                        if name:
                            return name

        # Some providers embed model name in invocation params
        invocation = kwargs.get("invocation_params", {})
        return invocation.get("model", invocation.get("model_name", settings.default_model))

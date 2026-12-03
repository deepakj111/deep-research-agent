import asyncio
import functools
from typing import Literal

from pydantic import BaseModel

from agent.middleware.input_sanitizer import sanitize_query
from agent.state import ResearchState
from config.settings import settings
from utils.callbacks import TokenCostCallback
from utils.llm_factory import get_chat_model


class ClassifierOutput(BaseModel):
    difficulty: Literal["narrow", "broad", "ambiguous"]
    reasoning: str
    relevant_sources: list[Literal["web", "arxiv", "github"]]


@functools.lru_cache(maxsize=1)
def _get_llm():
    return get_chat_model(
        settings.default_model, temperature=settings.classifier_temperature
    ).with_structured_output(ClassifierOutput)


CLASSIFIER_PROMPT = """Classify this research query across any subject (technology, science, history, finance, health, business, or general knowledge):

Query: {query}

1. Difficulty levels:
- broad: ALWAYS classify as broad if the query:
  * Involves comparing multiple entities, models, products, systems, methods, or theories (e.g., "compare top ai models", "Claude vs GPT", "electric vs hybrid vehicles", "mRNA vs traditional vaccines")
  * Asks for an overview, state-of-the-art landscape, historical evolution, or market analysis
  * Requires multi-dimensional evaluation (e.g. performance benchmarks, economics/pricing, architecture, trade-offs)
- narrow: ONLY for specific, single-entity fact inquiries or focused lookups (e.g., "What is the capital of Peru?", "How does an alternator work?", "What is the boiling point of ethanol?", "Current Bitcoin price")
- ambiguous: Highly terse or unclear single-word queries lacking direction (e.g., "quantum", "cancer cures", "intelligence")

2. Relevant sources — apply STRICT selection rules:
- web: ALWAYS include for any query. Covers live web data, benchmark reports, news, company releases, market analysis, encyclopedic facts.
- arxiv: ONLY select when the query is explicitly about academic scientific/mathematical/computer science literature (e.g., machine learning papers, physics, biotechnology research, theoretical mathematics). NEVER select for general product comparisons, finance, history, business, or everyday consumer topics.
- github: ONLY select when the query explicitly involves developer codebases, open-source repositories, programming frameworks (e.g. LangChain, PyTorch, React), developer tools, or API implementation code. NEVER select for non-code topics, conceptual comparisons, business, or general research.

Output JSON matching the schema."""


async def run(state: ResearchState) -> dict:
    # ── Prompt injection defense ──────────────────────────────────────────
    # Sanitize before any LLM sees the query. The classifier is the first
    # LLM-touching node, so this protects the entire downstream pipeline.
    sanitized = sanitize_query(state["query"])
    query = sanitized.text

    thought_entries: list[str] = []
    if sanitized.was_modified:
        thought_entries.append(
            f"[InputSanitizer] Detected {sanitized.total_detections} prompt injection "
            f"pattern(s): {sanitized.detection_counts}. Query sanitized before classification."
        )

    cb = TokenCostCallback()
    result: ClassifierOutput = await asyncio.wait_for(  # type: ignore[assignment]
        _get_llm().ainvoke(
            CLASSIFIER_PROMPT.format(query=query),
            config={"callbacks": [cb]},
        ),
        timeout=settings.classifier_timeout_seconds,
    )

    # Fallback to web if LLM or mock returns empty/missing list
    sources = getattr(result, "relevant_sources", ["web"]) or ["web"]

    # ── Update run metadata with cost ─────────────────────────────────────
    meta = state.get("run_metadata")
    if meta:
        meta.total_input_tokens += cb.total_input_tokens
        meta.total_output_tokens += cb.total_output_tokens
        meta.estimated_cost_usd += cb.total_cost_usd

    thought_entries.append(
        f"[Classifier] Query classified as '{result.difficulty}'. "
        f"Selected sources: {sources}. "
        f"Reason: {result.reasoning}"
    )

    return {
        "query": query,  # propagate sanitized query to all downstream nodes
        "query_difficulty": result.difficulty,
        "relevant_sources": sources,
        "run_metadata": meta,
        "thought_log": thought_entries,
    }

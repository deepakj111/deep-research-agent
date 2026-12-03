"""
evaluation/evaluator.py

LLM-as-judge evaluation pipeline for the DeepResearch Agent.

Scoring model: Configurable via settings.evaluator_model with structured output (temperature=0).
Six dimensions, each rated 0–5, then normalized to [0, 1].

Design choices:
  • Lazy LLM instantiation — no import-time client creation, which would
    fail if provider credentials are not set (e.g. during unit test collection).
  • evaluate_report() is the primary async entry point; compute_grounding_rate()
    provides deterministic citation grounding verification.
"""

from __future__ import annotations

import asyncio
import functools
import logging
from typing import Any

from pydantic import BaseModel, Field

from agent.state import ReportOutput
from config.settings import settings

logger = logging.getLogger(__name__)

# ──────────────────────────── Score Model ────────────────────────────────────


class EvalScores(BaseModel):
    """Per-dimension quality scores for a single research report."""

    faithfulness: float = Field(
        ge=0,
        le=5,
        description="All claims grounded in retrieved sources, not hallucinated.",
    )
    answer_relevancy: float = Field(
        ge=0,
        le=5,
        description="Report fully and directly addresses the original query.",
    )
    source_coverage: float = Field(
        ge=0,
        le=5,
        description="Report draws from all three source types: web, arXiv, GitHub.",
    )
    citation_accuracy: float = Field(
        ge=0,
        le=5,
        description="In-text citations link to sources that were actually fetched.",
    )
    hallucination_check: float = Field(
        ge=0,
        le=5,
        description="Are there any claims or citations that are fabricated and not present in the retrieved source list? 5 = no hallucination.",
    )
    coherence: float = Field(
        ge=0,
        le=5,
        description="Logical structure, no repetition, clear professional narrative.",
    )
    overall_notes: str = Field(
        default="",
        description="Brief evaluator notes on the report's key strengths and weaknesses.",
    )

    @property
    def normalized_average(self) -> float:
        """Mean score normalized to [0, 1] (divides by max possible score of 30)."""
        total = (
            self.faithfulness
            + self.answer_relevancy
            + self.source_coverage
            + self.citation_accuracy
            + self.hallucination_check
            + self.coherence
        )
        return round(total / 30.0, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "faithfulness": self.faithfulness,
            "answer_relevancy": self.answer_relevancy,
            "source_coverage": self.source_coverage,
            "citation_accuracy": self.citation_accuracy,
            "hallucination_check": self.hallucination_check,
            "coherence": self.coherence,
            "overall_notes": self.overall_notes,
            "normalized_average": self.normalized_average,
        }


def compute_grounding_rate(report: ReportOutput) -> float:
    """Compute the deterministic grounding rate of key findings against retrieved sources.

    Returns:
        float in [0.0, 1.0] representing the fraction of in-text citations that match
        actually-retrieved sources by URL or title.
    """
    all_citations = [c for kf in report.key_findings for c in kf.citations]
    if not all_citations:
        return 1.0 if not report.key_findings else 0.0

    retrieved_urls = {
        s.source_url.strip().lower() for s in report.sources if getattr(s, "source_url", None)
    }
    retrieved_titles = {
        s.title.strip().lower() for s in report.sources if getattr(s, "title", None)
    }

    grounded = 0
    for citation in all_citations:
        c_url = citation.source_url.strip().lower() if citation.source_url else ""
        c_title = citation.title.strip().lower() if citation.title else ""
        if (c_url and c_url in retrieved_urls) or (c_title and c_title in retrieved_titles):
            grounded += 1

    return round(grounded / len(all_citations), 4)


# ──────────────────────────── Prompt ─────────────────────────────────────────

_EVAL_RUBRIC = """\
You are an expert research quality evaluator. Score the following report on six
dimensions. Be strict — a 5 requires near-perfection. Output JSON only.

## Original Research Query
{query}

## Report Under Evaluation
{report}

## Sources Actually Retrieved During Research
{sources}

## Scoring Rubric (each dimension: 0.0 – 5.0, floats allowed)

**faithfulness**
  Are all factual claims grounded in the retrieved sources listed above?
  5 = Every claim is traceable to a source with no fabrications.
  0 = Many unsupported or hallucinated claims.

**answer_relevancy**
  Does the report fully and directly address the original query?
  5 = Query answered comprehensively with appropriate depth.
  0 = Report is off-topic, superficial, or misses the question.

**source_coverage**
  Does the report draw substantively from all three source types?
  (web sources, arXiv academic papers, AND GitHub repositories)
  5 = All three types used with meaningful content.
  0 = Only one type used, or none at all.

**citation_accuracy**
  Are inline citations accurate and linked to actually-fetched content?
  5 = All citations verified against the source list above.
  0 = Citations are fabricated, missing, or link to unfetched pages.

**hallucination_check**
  Are there any claims or citations that are fabricated and not present in the retrieved source list?
  5 = No hallucinated claims or citations.
  0 = Severe hallucination detected.

**coherence**
  Is the report logically structured, non-repetitive, and well-written?
  5 = Professional quality, flows naturally, clear section hierarchy.
  0 = Incoherent, disorganized, heavily repetitive.

Output only a JSON object matching this schema — no prose outside the JSON:
{{
  "faithfulness": <float>,
  "answer_relevancy": <float>,
  "source_coverage": <float>,
  "citation_accuracy": <float>,
  "hallucination_check": <float>,
  "coherence": <float>,
  "overall_notes": "<string>"
}}
"""

# ──────────────────────── Lazy LLM Instance ──────────────────────────────────


@functools.lru_cache(maxsize=1)
def _get_eval_llm():
    """Lazily construct the evaluation LLM to avoid import-time side effects.

    Uses settings.evaluator_model (e.g. gemini-2.5-pro) which provides a stronger
    evaluator judge than the generation model (gemini-2.5-flash).
    """
    from config.settings import settings  # noqa: PLC0415
    from utils.llm_factory import get_chat_model  # noqa: PLC0415

    return get_chat_model(
        settings.evaluator_model,
        model_provider=settings.evaluator_provider,
        temperature=0.0,
    ).with_structured_output(EvalScores)


# ──────────────────────── Report Formatting Helpers ──────────────────────────


def _build_report_text(report: ReportOutput) -> str:
    """Flatten a ReportOutput into a plain-text string for the evaluator prompt."""
    parts = [
        f"# {report.title}",
        f"\n## Executive Summary\n{report.executive_summary}",
    ]
    if getattr(report, "introduction", None):
        parts.append(f"\n## Context & Introduction\n{report.introduction}")
    if getattr(report, "detailed_analysis", None):
        parts.append(f"\n## In-Depth Analysis\n{report.detailed_analysis}")

    parts.append("\n## Key Findings")
    for i, finding in enumerate(report.key_findings[:15], 1):
        parts.append(f"\n### {i}. {finding.claim}")
        parts.append(f"Confidence: {finding.confidence}")
        for citation in finding.citations[:3]:
            parts.append(f"  - Source: {citation.title} ({citation.source_url})")

    if report.emerging_trends:
        parts.append("\n## Emerging Trends")
        parts.extend(f"- {t}" for t in report.emerging_trends)

    if report.model_disagreements:
        parts.append("\n## Model Disagreements")
        parts.extend(f"> {d}" for d in report.model_disagreements)

    return "\n".join(parts)


def _build_source_list(report: ReportOutput) -> str:
    """Produce a compact source inventory for faithfulness checking."""
    if not report.sources:
        return "(no sources recorded)"
    lines = []
    for src in report.sources[:40]:  # cap to stay within token limits
        lines.append(
            f"[{src.source_type.upper()}] {src.title} — {src.source_url} "
            f"(trust: {src.trust_score:.2f})"
        )
    return "\n".join(lines)


# ──────────────────────────── Public API ─────────────────────────────────────


async def evaluate_report(
    query: str,
    report: ReportOutput,
    *,
    timeout_seconds: float = settings.evaluator_timeout_seconds,
) -> EvalScores:
    """
    Evaluate a research report using the configured evaluator LLM (`settings.evaluator_model`).

    Args:
        query:           The original natural-language research query.
        report:          The completed ReportOutput from the agent's writer node.
        timeout_seconds: Hard timeout for the evaluation LLM call.

    Returns:
        EvalScores with per-dimension ratings and a normalized_average property.

    Raises:
        asyncio.TimeoutError: If the evaluation LLM does not respond in time.
        Exception:            Any LLM call errors are propagated to the caller.
    """
    llm = _get_eval_llm()

    report_text = _build_report_text(report)
    # Guard against enormous reports that would blow past the eval model's context
    if len(report_text) > 12_000:
        report_text = report_text[:12_000] + "\n\n[TRUNCATED FOR EVALUATION]"

    prompt = _EVAL_RUBRIC.format(
        query=query,
        report=report_text,
        sources=_build_source_list(report),
    )

    result = await asyncio.wait_for(llm.ainvoke(prompt), timeout=timeout_seconds)
    return result  # type: ignore[return-value]

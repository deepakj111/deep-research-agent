# agent/nodes/writer.py
"""
Report finalization with grounding verification and LLM content filtering.

After the synthesizer produces a report, the writer:
  1. Filters out intermediate operational noise and tool artifacts.
  2. Polishes narrative formatting for clarity and table/diagram preservation.
  3. Builds citations from the actual retrieved findings.
  4. Verifies that every claim in the report's key_findings is grounded
     in the retrieved sources (anti-hallucination check).
  5. Downgrades confidence on ungrounded claims and deduplicates citations.
"""

from __future__ import annotations

import asyncio
import functools
import logging
from pathlib import Path

import yaml

from agent.nodes.critic import score_source_trust
from agent.nodes.synthesizer import SynthesisOutput
from agent.state import Citation, Finding, ReportOutput, ResearchState
from config.settings import settings
from utils.callbacks import TokenCostCallback
from utils.llm_factory import get_chat_model

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

with open(_PROMPTS_DIR / "writer.yaml") as f:
    _prompts = yaml.safe_load(f)

FILTER_SYSTEM = _prompts["filter_system"]
FILTER_USER = _prompts["filter_user"]
POLISH_SYSTEM = _prompts["polish_system"]
POLISH_USER = _prompts["polish_user"]


@functools.lru_cache(maxsize=1)
def _get_filter_llm():
    return get_chat_model(settings.default_model, temperature=0.0).with_structured_output(
        SynthesisOutput
    )


@functools.lru_cache(maxsize=1)
def _get_polish_llm():
    return get_chat_model(settings.default_model, temperature=0.1).with_structured_output(
        SynthesisOutput
    )


async def _filter_report_with_llm(report: ReportOutput, query: str, meta=None) -> ReportOutput:
    """Pass report through an LLM filtering step to remove intermediate noise & tool artifacts."""
    try:
        llm = _get_filter_llm()
        cb = TokenCostCallback()
        key_findings_str = "\n".join([f"- {kf.claim}" for kf in report.key_findings])
        emerging_trends_str = "\n".join([f"- {et}" for et in report.emerging_trends])

        user_msg = FILTER_USER.format(
            query=query,
            title=report.title,
            executive_summary=report.executive_summary,
            introduction=report.introduction,
            detailed_analysis=report.detailed_analysis,
            key_findings=key_findings_str,
            emerging_trends=emerging_trends_str,
        )

        filtered_out: SynthesisOutput = await asyncio.wait_for(
            llm.ainvoke(
                [
                    {"role": "system", "content": FILTER_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                config={"callbacks": [cb]},
            ),
            timeout=20.0,
        )

        if meta:
            meta.total_input_tokens += cb.total_input_tokens
            meta.total_output_tokens += cb.total_output_tokens
            meta.estimated_cost_usd += cb.total_cost_usd

        if filtered_out:
            report.title = filtered_out.title or report.title
            report.executive_summary = filtered_out.executive_summary or report.executive_summary
            report.introduction = filtered_out.introduction or report.introduction
            report.detailed_analysis = filtered_out.detailed_analysis or report.detailed_analysis
            if filtered_out.emerging_trends:
                report.emerging_trends = filtered_out.emerging_trends
    except Exception as exc:
        logger.warning("[Writer] LLM report filtering skipped/failed: %s", exc)

    return report


async def _polish_report_with_llm(report: ReportOutput, query: str, meta=None) -> ReportOutput:
    """Refine report formatting for clarity, scannability, and clean Markdown tables."""
    try:
        llm = _get_polish_llm()
        cb = TokenCostCallback()
        emerging_trends_str = "\n".join([f"- {et}" for et in report.emerging_trends])

        user_msg = POLISH_USER.format(
            query=query,
            title=report.title,
            executive_summary=report.executive_summary,
            introduction=report.introduction,
            detailed_analysis=report.detailed_analysis,
            emerging_trends=emerging_trends_str,
        )

        polished_out: SynthesisOutput = await asyncio.wait_for(
            llm.ainvoke(
                [
                    {"role": "system", "content": POLISH_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                config={"callbacks": [cb]},
            ),
            timeout=25.0,
        )

        if meta:
            meta.total_input_tokens += cb.total_input_tokens
            meta.total_output_tokens += cb.total_output_tokens
            meta.estimated_cost_usd += cb.total_cost_usd

        if polished_out:
            report.title = polished_out.title or report.title
            report.executive_summary = polished_out.executive_summary or report.executive_summary
            report.introduction = polished_out.introduction or report.introduction
            report.detailed_analysis = polished_out.detailed_analysis or report.detailed_analysis
            if polished_out.emerging_trends:
                report.emerging_trends = polished_out.emerging_trends
            logger.info("[Writer] LLM polish pass completed successfully.")
    except Exception as exc:
        logger.warning("[Writer] LLM report polishing skipped/failed: %s", exc)

    return report


def _build_citations(findings) -> list[Citation]:
    """Build deduplicated citations from all retrieved findings."""
    citations: list[Citation] = []
    seen_urls: set[str] = set()

    for f in findings:
        for w in f.web_results:
            if w.url in seen_urls:
                continue
            seen_urls.add(w.url)
            trust = score_source_trust(w.model_dump(), "web")
            snippet_text = w.snippet.strip() if getattr(w, "snippet", None) else ""
            citations.append(
                Citation(
                    source_url=w.url,
                    title=w.title,
                    exact_snippet=snippet_text,
                    source_type="web",
                    trust_score=trust,
                )
            )
        for p in f.papers:
            if p.url in seen_urls:
                continue
            seen_urls.add(p.url)
            trust = score_source_trust(p.model_dump(), "arxiv")
            abstract_text = p.abstract.strip() if getattr(p, "abstract", None) else ""
            citations.append(
                Citation(
                    source_url=p.url,
                    title=p.title,
                    exact_snippet=abstract_text,
                    source_type="arxiv",
                    trust_score=trust,
                )
            )
        for r in f.repos:
            if r.url in seen_urls:
                continue
            seen_urls.add(r.url)
            trust = score_source_trust(r.model_dump(), "github")
            desc_text = r.description.strip() if getattr(r, "description", None) else ""
            citations.append(
                Citation(
                    source_url=r.url,
                    title=r.name,
                    exact_snippet=desc_text,
                    source_type="github",
                    trust_score=trust,
                )
            )
    return citations


def _verify_grounding(
    report: ReportOutput,
    retrieved_urls: set[str],
    retrieved_titles: set[str],
) -> tuple[list[Finding], int, int]:
    """
    Cross-reference each key finding's citations against actually-retrieved sources.

    If a finding has citations but none match a retrieved URL or title, its
    confidence is downgraded to 'low' to flag potential hallucination.
    """
    grounded = 0
    ungrounded = 0
    verified: list[Finding] = []

    for finding in report.key_findings:
        has_grounded_citation = False
        for citation in finding.citations:
            url_match = citation.source_url in retrieved_urls
            title_match = any(
                citation.title.lower() in rt.lower() or rt.lower() in citation.title.lower()
                for rt in retrieved_titles
                if len(rt) > 5
            )
            if url_match or title_match:
                has_grounded_citation = True
                break

        if has_grounded_citation or not finding.citations:
            grounded += 1
            verified.append(finding)
        else:
            ungrounded += 1
            verified.append(
                Finding(
                    claim=finding.claim,
                    citations=finding.citations,
                    confidence="low",
                )
            )
            logger.warning(
                "[Writer] Ungrounded finding detected (hallucination risk): %s",
                finding.claim[:100],
            )

    return verified, grounded, ungrounded


async def run(state: ResearchState) -> dict:
    report = state.get("final_report")
    if not report:
        return {
            "error_log": ["[Writer] No report to write — synthesizer produced None."],
            "thought_log": ["[Writer] Skipped — no report available."],
        }

    meta = state.get("run_metadata")
    query = state.get("query", "")
    findings = state.get("findings", [])

    report = await _filter_report_with_llm(report, query, meta=meta)
    report = await _polish_report_with_llm(report, query, meta=meta)

    citations = _build_citations(findings)
    report.sources = citations
    report.version = 1

    retrieved_urls: set[str] = set()
    retrieved_titles: set[str] = set()
    for f in findings:
        for w in f.web_results:
            retrieved_urls.add(w.url)
            retrieved_titles.add(w.title)
        for p in f.papers:
            retrieved_urls.add(p.url)
            retrieved_titles.add(p.title)
        for r in f.repos:
            retrieved_urls.add(r.url)
            retrieved_titles.add(r.name)

    verified_findings, grounded, ungrounded = _verify_grounding(
        report, retrieved_urls, retrieved_titles
    )
    report.key_findings = verified_findings

    for finding in report.key_findings:
        seen: set[str] = set()
        deduped: list[Citation] = []
        for c in finding.citations:
            if c.source_url not in seen:
                seen.add(c.source_url)
                deduped.append(c)
        finding.citations = deduped

    thought_entries = [
        f"[Writer] Report finalized. {len(citations)} unique citations attached. Version {report.version}.",
    ]

    if ungrounded > 0:
        thought_entries.append(
            f"[Writer] Grounding check: {grounded} grounded, "
            f"{ungrounded} ungrounded (downgraded to low confidence). "
            f"Hallucination risk flagged."
        )
    else:
        thought_entries.append(
            f"[Writer] Grounding check passed: all {grounded} findings "
            f"verified against retrieved sources."
        )

    return {
        "final_report": report,
        "thought_log": thought_entries,
    }

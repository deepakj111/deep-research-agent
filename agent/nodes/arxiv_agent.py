import asyncio
import contextlib
import time

from agent.circuit_breaker import circuit_breakers
from agent.middleware.pii_filter import filter_pii_simple
from agent.retry_policy import ToolDegradedError, retry_with_policy
from agent.state import ArxivPaper, ResearchFindings, ResearchState
from config.profiles import load_profile
from config.settings import settings
from observability.tracer import ToolCallRecord, get_tracer
from utils.auth import get_jwt_token
from utils.mcp_helpers import get_mcp_tool, parse_mcp_raw_results

# Limit concurrent arXiv MCP calls across all parallel agents
_semaphore = asyncio.Semaphore(settings.agent_max_concurrency)


async def run(state: ResearchState) -> dict:
    # Supervisor's Send() always passes exactly one subquestion per agent invocation.
    subquestions = state.get("subquestions", [])
    subquestion = subquestions[0] if subquestions else ""

    profile = load_profile(state.get("profile", "deep"))
    max_papers = profile.get("max_arxiv_papers", 2)
    run_id = state.get("run_id", "")

    papers: list[ArxivPaper] = []
    errors: list[str] = []
    start = time.perf_counter()
    success = True

    from utils.query_cleaner import clean_search_query, is_paper_relevant

    cleaned_query = clean_search_query(subquestion, target="arxiv")

    try:
        async with _semaphore:
            fetch_tool = await get_mcp_tool(
                "arxiv", settings.arxiv_mcp_url, get_jwt_token(), "fetch_papers"
            )

            async def _call_with_cb():
                async def _inner():
                    return await asyncio.wait_for(
                        fetch_tool.ainvoke({"query": cleaned_query, "max_papers": max_papers}),
                        timeout=12.0,
                    )

                return await circuit_breakers["fetch_papers"].call(_inner())

            raw = await retry_with_policy("fetch_papers", _call_with_cb)

            parsed_list = parse_mcp_raw_results(raw)
            raw_papers = [ArxivPaper(**p) for p in parsed_list]
            # Filter out papers with 0 topical relevance to prevent hallucinated citations
            papers = [p for p in raw_papers if is_paper_relevant(p.title, p.abstract, subquestion)]

            # PII scrub string fields after model construction
            for paper in papers:
                paper.title = filter_pii_simple(paper.title)
                paper.abstract = filter_pii_simple(paper.abstract)
    except ToolDegradedError as e:
        # Non-critical tool — degrade gracefully per policy
        errors.append(e.failure_note)
        success = False
    except Exception as e:
        error_msg = f"fetch_papers [{type(e).__name__}]: {str(e)[:200]}"
        errors.append(error_msg)
        success = False

    latency_ms = (time.perf_counter() - start) * 1000

    # ── Observability ──────────────────────────────────────────────────────────
    with contextlib.suppress(Exception):
        await get_tracer().log_tool_call(
            ToolCallRecord(
                run_id=run_id,
                node_name="arxiv_agent",
                tool_name="fetch_papers",
                input_summary=subquestion[:200],
                success=success,
                latency_ms=round(latency_ms, 2),
                error_message=errors[0] if errors else None,
            )
        )

    findings = ResearchFindings(
        subquestion=subquestion,
        papers=papers,
        tool_errors=errors,
    )

    status = f"DEGRADED: {errors[0]}" if errors else f"{len(papers)} papers"
    return {
        "findings": [findings],
        "thought_log": [f"[ArxivAgent] '{subquestion[:60]}...' → {status}"],
    }

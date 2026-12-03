# tests/unit/test_agent_nodes.py
import pytest

from agent.state import (
    CritiqueOutput,
    ResearchFindings,
    ResearchState,
    RunMetadata,
    WebResult,
)


@pytest.fixture
def base_state():
    return ResearchState(
        query="Latest advances in quantum computing 2025",
        profile="deep",
        run_id="unit-test-001",
        query_difficulty="narrow",
        subquestions=["What are the latest quantum computing breakthroughs?"],
        approved_plan=True,
        findings=[],
        critique=None,
        iteration_count=0,
        final_report=None,
        run_metadata=RunMetadata(run_id="unit-test-001", profile="deep"),
        error_log=[],
        thought_log=[],
    )


class TestCriticNode:
    def test_should_continue_returns_synthesize_when_no_critique(self, base_state):
        from agent.nodes.critic import should_continue

        assert should_continue(base_state) == "synthesize"

    def test_should_continue_returns_synthesize_when_max_iterations(self, base_state):
        from agent.nodes.critic import should_continue

        base_state["run_metadata"] = RunMetadata(run_id="test", profile="deep", iteration_count=15)
        assert should_continue(base_state) == "synthesize"

    def test_should_continue_loops_when_critique_says_so(self, base_state):
        from agent.nodes.critic import should_continue

        base_state["critique"] = CritiqueOutput(
            coverage_score=0.4,
            recency_score=0.5,
            depth_score=0.5,
            source_diversity_score=0.3,
            missing_areas=["academic papers missing"],
            should_continue=True,
            reasoning="Coverage is insufficient",
        )
        base_state["run_metadata"] = RunMetadata(run_id="test", profile="deep", iteration_count=2)
        assert should_continue(base_state) == "continue"

    @pytest.mark.asyncio
    async def test_critic_run_short_circuits_on_max_iterations(self, base_state):
        from agent.nodes.critic import run
        from config.settings import settings

        base_state["run_metadata"] = RunMetadata(
            run_id="test", profile="deep", iteration_count=settings.max_iterations - 1
        )
        result = await run(base_state)

        assert result["critique"].should_continue is False
        assert "short-circuiting" in result["thought_log"][0].lower()

    @pytest.mark.asyncio
    async def test_confidence_gated_early_termination(self, base_state):
        from unittest.mock import AsyncMock, patch

        from agent.nodes.critic import run
        from agent.state import ArxivPaper, CritiqueOutput, ResearchFindings, WebResult

        # 4 high-trust sources across web and papers
        base_state["findings"] = [
            ResearchFindings(
                subquestion="Q1",
                web_results=[
                    WebResult(
                        url="https://nature.com/article1",
                        title="T1",
                        snippet="s1",
                        relevance_score=0.9,
                    ),
                    WebResult(
                        url="https://arxiv.org/html/2",
                        title="T2",
                        snippet="s2",
                        relevance_score=0.95,
                    ),
                ],
                papers=[
                    ArxivPaper(
                        arxiv_id="2501.0001",
                        title="P1",
                        abstract="A1",
                        authors=["A"],
                        published_date="2025-01-01",
                        url="https://arxiv.org/abs/2501.0001",
                        trust_score=0.8,
                    ),
                    ArxivPaper(
                        arxiv_id="2501.0002",
                        title="P2",
                        abstract="A2",
                        authors=["B"],
                        published_date="2025-01-01",
                        url="https://arxiv.org/abs/2501.0002",
                        trust_score=0.85,
                    ),
                ],
            )
        ]
        mock_critique = CritiqueOutput(
            coverage_score=0.72,
            recency_score=0.8,
            depth_score=0.75,
            source_diversity_score=0.7,
            missing_areas=["minor detail"],
            should_continue=True,
            reasoning="Slightly incomplete",
        )
        with patch("agent.nodes.critic._get_llm") as mock_get_llm:
            mock_llm = AsyncMock()
            mock_llm.ainvoke = AsyncMock(return_value=mock_critique)
            mock_get_llm.return_value = mock_llm

            res = await run(base_state)
            assert res["critique"].should_continue is False


class TestWriterNode:
    @pytest.mark.asyncio
    async def test_writer_returns_error_log_when_no_report(self, base_state):
        from agent.nodes.writer import run

        result = await run(base_state)
        assert "error_log" in result
        assert len(result["error_log"]) > 0

    @pytest.mark.asyncio
    async def test_writer_attaches_citations(self, base_state):
        from unittest.mock import AsyncMock, patch

        from agent.nodes.writer import run
        from agent.state import Citation, Finding, ReportOutput

        report = ReportOutput(
            title="Test Report",
            executive_summary="A test summary.",
            key_findings=[
                Finding(
                    claim="Quantum computing advanced significantly",
                    citations=[
                        Citation(
                            source_url="https://arxiv.org/test",
                            title="Test Paper",
                            exact_snippet="snippet",
                            source_type="arxiv",
                            trust_score=0.8,
                        )
                    ],
                    confidence="high",
                )
            ],
            emerging_trends=["Quantum error correction improving"],
        )
        base_state["final_report"] = report
        base_state["findings"] = [
            ResearchFindings(
                subquestion="test",
                web_results=[WebResult(url="https://example.com", title="Test", snippet="snippet")],
            )
        ]
        with (
            patch(
                "agent.nodes.writer._filter_report_with_llm",
                new=AsyncMock(side_effect=lambda r, q, meta=None: r),
            ),
            patch(
                "agent.nodes.writer._polish_report_with_llm",
                new=AsyncMock(side_effect=lambda r, q, meta=None: r),
            ),
        ):
            result = await run(base_state)
        assert result["final_report"].sources is not None
        assert len(result["final_report"].sources) > 0


class TestSupervisorNode:
    @pytest.mark.asyncio
    async def test_fan_out_produces_correct_send_count(self, base_state):
        from langgraph.types import Command, Send

        from agent.nodes.supervisor import run

        base_state["subquestions"] = ["Q1 paper", "Q2 code", "Q3 general"]
        base_state["findings"] = []

        result = await run(base_state)
        assert isinstance(result, Command)
        assert isinstance(result.goto, list)
        assert len(result.goto) >= 3
        assert all(isinstance(s, Send) for s in result.goto)

    @pytest.mark.asyncio
    async def test_empty_subquestions_goes_to_critic(self, base_state):
        from langgraph.types import Command

        from agent.nodes.supervisor import run

        base_state["subquestions"] = []
        result = await run(base_state)
        assert isinstance(result, Command)
        assert result.goto == "critic"

    @pytest.mark.asyncio
    async def test_adaptive_source_reallocation_when_arxiv_yields_zero(self, base_state):
        from langgraph.types import Command

        from agent.nodes.supervisor import run
        from agent.state import ResearchFindings, WebResult

        base_state["subquestions"] = ["Investigate quantum error mitigation"]
        base_state["relevant_sources"] = ["web", "arxiv"]
        base_state["run_metadata"].iteration_count = 1
        base_state["findings"] = [
            ResearchFindings(
                subquestion="Prior question",
                web_results=[WebResult(url="https://example.com/q1", title="Q1", snippet="snip")],
                papers=[],
            )
        ]

        result = await run(base_state)
        assert isinstance(result, Command)
        send_targets = [s.node for s in result.goto]
        assert "arxiv_agent" not in send_targets
        assert "web_agent" in send_targets
        assert any("reallocated to web search" in log for log in result.update["thought_log"])

    def test_keyword_matching_uses_word_boundaries(self):
        from agent.nodes.supervisor import _GITHUB_KEYWORDS, _matches_keywords

        assert not _matches_keywords("Digital marketing trends and capital flows", _GITHUB_KEYWORDS)
        assert _matches_keywords("Open-source git workflow and API SDK", _GITHUB_KEYWORDS)


class TestCostEstimator:
    """Tests for the dynamic cost estimator backed by LiteLLM community pricing."""

    _TEST_COST_MAP: dict = {
        "gpt-5": {"input_cost_per_token": 1.25e-06, "output_cost_per_token": 1e-05},
        "gpt-5-mini": {"input_cost_per_token": 2.5e-07, "output_cost_per_token": 2e-06},
        "gpt-4o": {"input_cost_per_token": 2.5e-06, "output_cost_per_token": 1e-05},
    }

    def setup_method(self):
        """Reset the cached cost map and inject test data."""
        import utils.cost_estimator as mod

        mod._cost_map = self._TEST_COST_MAP.copy()

    def teardown_method(self):
        """Clear the cost map after each test."""
        import utils.cost_estimator as mod

        mod._cost_map = None

    def test_gpt5_cost_calculation(self):
        from utils.cost_estimator import estimate_cost

        cost = estimate_cost("gpt-5", 1_000_000, 1_000_000)
        assert cost == 11.25

    def test_gpt5_mini_cost_calculation(self):
        from utils.cost_estimator import estimate_cost

        cost = estimate_cost("gpt-5-mini", 1_000_000, 1_000_000)
        assert cost == 2.25

    def test_unknown_model_falls_back_to_gpt5_pricing(self):
        from utils.cost_estimator import estimate_cost

        cost = estimate_cost("unknown-model", 1_000_000, 0)
        assert cost == 1.25

    def test_gpt4o_cost_calculation(self):
        from utils.cost_estimator import estimate_cost

        cost = estimate_cost("gpt-4o", 1_000_000, 1_000_000)
        assert cost == 12.50

    def test_fetch_and_cache_populates_cost_map(self, monkeypatch):
        """Verify the fetch-and-cache mechanism works with a mocked HTTP response."""

        import utils.cost_estimator as mod

        # Reset to force a fresh fetch
        mod._cost_map = None

        # Mock _cache_is_fresh to return False (force network fetch)
        monkeypatch.setattr(mod, "_cache_is_fresh", lambda: False)

        # Mock _fetch_and_cache to return test data (no real HTTP call)
        mock_data = {
            **self._TEST_COST_MAP,
            "extra-model": {"input_cost_per_token": 1e-06, "output_cost_per_token": 2e-06},
        }
        monkeypatch.setattr(mod, "_fetch_and_cache", lambda: mock_data)

        cost_map = mod._get_cost_map()
        assert len(cost_map) == 4
        assert "extra-model" in cost_map


class TestReportFormatter:
    def test_to_markdown_contains_title(self):
        from agent.state import Citation, Finding, ReportOutput
        from utils.report_formatter import to_markdown

        report = ReportOutput(
            title="Test Report Title",
            executive_summary="Summary here.",
            key_findings=[
                Finding(
                    claim="Finding one",
                    citations=[
                        Citation(
                            source_url="https://example.com",
                            title="Source",
                            exact_snippet="snippet",
                            source_type="web",
                            trust_score=0.7,
                        )
                    ],
                    confidence="high",
                )
            ],
            emerging_trends=["Trend A"],
        )
        md = to_markdown(report)
        assert "# Test Report Title" in md
        assert "## Executive Summary" in md
        assert "## Key Findings" in md
        assert "Trend A" in md


class TestSynthesizerEdgeCases:
    @pytest.mark.asyncio
    async def test_synthesizer_returns_none_report_when_both_models_fail(self, base_state):
        from unittest.mock import MagicMock, patch

        from agent.nodes.synthesizer import run

        base_state["findings"] = []

        # Patch _invoke_synth_llm to raise for both calls (bypasses tenacity retry)
        # Also patch LLM getters so init_chat_model is never called (no API key in CI)
        async def _fail(*args, **kwargs):
            raise RuntimeError("Model failed")

        with (
            patch("agent.nodes.synthesizer._get_primary", return_value=MagicMock()),
            patch("agent.nodes.synthesizer._get_secondary", return_value=MagicMock()),
            patch("agent.nodes.synthesizer._invoke_synth_llm", side_effect=_fail),
        ):
            result = await run(base_state)

            # When both models fail, final_report must be None
            assert result["final_report"] is None
            assert "error_log" in result
            assert len(result["error_log"]) > 0
            assert "0/2" in result["thought_log"][0]

    @pytest.mark.asyncio
    async def test_synthesizer_uses_fallback_when_one_model_fails(self, base_state):
        from unittest.mock import MagicMock, patch

        from agent.nodes.synthesizer import SynthesisOutput, run

        base_state["findings"] = []

        fallback_report = SynthesisOutput(
            title="Fallback",
            executive_summary="Summary",
            key_findings=[],
            emerging_trends=[],
        )

        call_count = 0

        async def _primary_fails_secondary_succeeds(llm, prompt, callbacks=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("Primary model failed")
            return fallback_report

        with (
            patch("agent.nodes.synthesizer._get_primary", return_value=MagicMock()),
            patch("agent.nodes.synthesizer._get_secondary", return_value=MagicMock()),
            patch(
                "agent.nodes.synthesizer._invoke_synth_llm",
                side_effect=_primary_fails_secondary_succeeds,
            ),
        ):
            result = await run(base_state)

            assert result["final_report"] is not None
            assert result["final_report"].title == "Fallback"
            assert "1/2" in result["thought_log"][0]


class TestSubAgents:
    @pytest.mark.asyncio
    async def test_web_agent_executes_search(self, base_state):
        from unittest.mock import AsyncMock, MagicMock, patch

        from agent.nodes.web_agent import run

        mock_tool = MagicMock()
        mock_tool.name = "search_web"
        mock_tool.ainvoke = AsyncMock(
            return_value=[
                {"url": "https://example.com", "title": "Test Title", "snippet": "Test Snippet"}
            ]
        )

        with (
            patch("agent.nodes.web_agent.get_mcp_tool", return_value=mock_tool),
            patch("agent.nodes.web_agent.get_jwt_token", return_value="fake_token"),
        ):
            res = await run(base_state)
            assert len(res["findings"]) == 1
            assert len(res["findings"][0].web_results) == 1
            assert res["findings"][0].web_results[0].title == "Test Title"
            assert res["findings"][0].tool_errors == []

    @pytest.mark.asyncio
    async def test_web_agent_handles_mcp_text_block_response(self, base_state):
        from unittest.mock import AsyncMock, MagicMock, patch

        from agent.nodes.web_agent import run

        mcp_text_block = [
            {
                "type": "text",
                "text": '[{"url": "https://example.com", "title": "MCP Title", "snippet": "MCP Snippet"}]',
            }
        ]

        mock_tool = MagicMock()
        mock_tool.name = "search_web"
        mock_tool.ainvoke = AsyncMock(return_value=mcp_text_block)

        with (
            patch("agent.nodes.web_agent.get_mcp_tool", return_value=mock_tool),
            patch("agent.nodes.web_agent.get_jwt_token", return_value="fake_token"),
        ):
            res = await run(base_state)
            assert len(res["findings"]) == 1
            assert len(res["findings"][0].web_results) == 1
            assert res["findings"][0].web_results[0].title == "MCP Title"
            assert res["findings"][0].tool_errors == []

    @pytest.mark.asyncio
    async def test_arxiv_agent_executes_fetch(self, base_state):
        from unittest.mock import AsyncMock, MagicMock, patch

        from agent.nodes.arxiv_agent import run

        mock_tool = MagicMock()
        mock_tool.name = "fetch_papers"
        mock_tool.ainvoke = AsyncMock(
            return_value=[
                {
                    "arxiv_id": "2501.12345",
                    "title": "Paper 1",
                    "abstract": "Abstract 1",
                    "authors": ["Author A"],
                    "published_date": "2025-01-01",
                    "url": "https://arxiv.org/abs/2501.12345",
                }
            ]
        )

        with (
            patch("agent.nodes.arxiv_agent.get_mcp_tool", return_value=mock_tool),
            patch("agent.nodes.arxiv_agent.get_jwt_token", return_value="fake_token"),
        ):
            res = await run(base_state)
            assert len(res["findings"]) == 1
            assert len(res["findings"][0].papers) == 1
            assert res["findings"][0].papers[0].title == "Paper 1"
            assert res["findings"][0].tool_errors == []

    @pytest.mark.asyncio
    async def test_github_agent_executes_search(self, base_state):
        from unittest.mock import AsyncMock, MagicMock, patch

        from agent.nodes.github_agent import run

        mock_tool = MagicMock()
        mock_tool.name = "search_repos"
        mock_tool.ainvoke = AsyncMock(
            return_value=[
                {
                    "name": "owner/repo",
                    "url": "https://github.com/owner/repo",
                    "description": "Repo desc",
                    "stars": 100,
                    "language": "Python",
                    "last_updated": "2025-01-01T00:00:00Z",
                }
            ]
        )

        with (
            patch("agent.nodes.github_agent.get_mcp_tool", return_value=mock_tool),
            patch("agent.nodes.github_agent.get_jwt_token", return_value="fake_token"),
        ):
            res = await run(base_state)
            assert len(res["findings"]) == 1
            assert len(res["findings"][0].repos) == 1
            assert res["findings"][0].repos[0].name == "owner/repo"
            assert res["findings"][0].tool_errors == []

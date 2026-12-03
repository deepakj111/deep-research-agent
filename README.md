# DeepResearch Agent

[![CI](https://github.com/deepakj111/deep-research-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/deepakj111/deep-research-agent/actions/workflows/ci.yml)
[![Security](https://github.com/deepakj111/deep-research-agent/actions/workflows/security.yml/badge.svg)](https://github.com/deepakj111/deep-research-agent/actions/workflows/security.yml)
[![Evaluation](https://github.com/deepakj111/deep-research-agent/actions/workflows/eval.yml/badge.svg)](https://github.com/deepakj111/deep-research-agent/actions/workflows/eval.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An autonomous deep research agent that accepts a natural-language query and produces a **structured, cited, multi-source research report** drawing from **live web search**, **academic papers (arXiv)**, and **GitHub repositories**.

Built with **LangGraph** for stateful orchestration, **Model Context Protocol (MCP)** for tool microservices, and a **provider-agnostic LLM pipeline** (OpenAI or Google Vertex AI / Gemini) with automated fallback and citation grounding verification.

---

## Key Features

| Feature | Description |
|---|---|
| **MCP Tool Servers** | Three independent `FastMCP` microservices (Web Search, arXiv, GitHub) over HTTP/SSE with JWT authentication and SQLite TTL caching. |
| **LangGraph Orchestration** | Stateful, resumable `StateGraph` with `HybridSqliteSaver` WAL checkpointing and Human-in-the-Loop (HITL) plan review via `interrupt_before=["supervisor"]`. |
| **Targeted Parallel Fan-Out** | Supervisor dispatches sub-questions to relevant source agents concurrently via LangGraph `Send`, with adaptive reallocation if a source yields zero results. |
| **Provider-Agnostic Synthesis** | Supports OpenAI and Google Vertex AI / Gemini (`utils/llm_factory.py`), with primary synthesis and automatic fallback to a secondary model. |
| **Critic & Budget Guard** | Quality-gated iteration loop with confidence-based early termination and hard graph-level limits on iterations and estimated USD spend. |
| **Resilience Middleware** | Per-tool retry policies (exponential/linear backoff with graceful degradation for arXiv/GitHub) paired with async-safe circuit breakers. |
| **Input & Output Guardrails** | Regex-based prompt injection sanitization on user queries, PII redaction on MCP tool outputs, and citation grounding verification in the writer node. |
| **Observability** | Async-safe SQLite tracer (`ResearchTracer`) logging runs, tool calls, node latencies, token counts, estimated costs, and evaluation scores, plus optional LangSmith tracing. |
| **LLM-as-Judge Evaluation** | Automated 6-dimension scoring (faithfulness, answer relevancy, source coverage, citation accuracy, hallucination check, coherence) with deterministic grounding rate checks. |
| **Docker Compose Stack** | 5-service stack (3 MCP servers, FastAPI gateway, Streamlit UI) with health checks, memory limits, and non-root containers. |

---

## Architecture Overview

```text
                    ┌─────────────┐
                    │  Streamlit  │  ← SSE streaming UI
                    │  :8501      │
                    └──────┬──────┘
                           │
                    ┌──────┴──────┐
                    │  FastAPI    │  ← Agent gateway, SSE endpoints, HITL
                    │  API :8080  │
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
     ┌────────┴───┐ ┌──────┴──────┐ ┌──┴──────────┐
     │ Web Search │ │   arXiv     │ │   GitHub    │
     │ MCP :8001  │ │  MCP :8002  │ │  MCP :8003  │
     │ (SQLite    │ │ (SQLite     │ │ (SQLite     │
     │  cache)    │ │  cache)     │ │  cache)     │
     └────────────┘ └─────────────┘ └─────────────┘
```

> See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the full graph topology, state schema, and SSE event reference.

---

## Evaluation & Quality Gates

The agent includes a 10-query multi-domain benchmark dataset (`evaluation/benchmark_queries.json`) evaluated across **6 LLM-as-judge dimensions** (0.0–5.0 each, normalized to `[0.0, 1.0]`):

- **Faithfulness** — claims traceable to retrieved sources
- **Answer Relevancy** — depth and alignment with the original query
- **Source Coverage** — effective use of web, arXiv, and GitHub sources
- **Citation Accuracy** — inline citations linked to fetched URLs
- **Hallucination Check** — absence of fabricated claims or invented links
- **Coherence** — logical structure and non-repetitive prose

In addition, `compute_grounding_rate()` deterministically verifies the fraction of key-finding citations that match retrieved URLs or titles.

```bash
# Quick verification on 3 queries
uv run python evaluation/run_benchmark.py --queries 3 --profile deep

# Full 10-query benchmark suite with CI threshold
uv run python evaluation/run_benchmark.py --profile deep --fail-below 0.75
```

---

## Quick Start

### Prerequisites

- **Python 3.11**
- **[uv](https://docs.astral.sh/uv/)**
- **Docker** (for containerized MCP servers and full stack runs)

### Setup

```bash
git clone https://github.com/deepakj111/deep-research-agent.git
cd deep-research-agent
uv sync --dev
cp .env.example .env
```

Configure `.env` with your credentials:

| Key | Purpose | Where to get it |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI provider (default `gpt-5-mini`) | [platform.openai.com](https://platform.openai.com/api-keys) |
| `GOOGLE_CLOUD_PROJECT` | Optional: Google Vertex AI ADC (`gemini-2.5-flash` / `pro`) | Google Cloud Console |
| `TAVILY_API_KEY` | Web search MCP server | [app.tavily.com](https://app.tavily.com) |
| `GITHUB_TOKEN` | GitHub MCP server | GitHub Developer Settings |
| `LANGCHAIN_API_KEY` | LangSmith tracing (optional) | [smith.langchain.com](https://smith.langchain.com) |
| `MCP_JWT_SECRET` | Shared HS256 secret for MCP auth | Random string (32+ chars) |
| `DEMO_USERNAME` / `DEMO_PASSWORD` | Streamlit login credentials | Set local demo values |

### Common Commands

```bash
make run          # Start full 5-service Docker stack
make dev          # Start with hot-reload volume mounts
make test         # Run unit + integration tests with coverage
make lint         # Run ruff check, ruff format --check, and mypy
make security     # Run uv audit and bandit static analysis
make benchmark    # Run LLM-as-judge benchmark suite
make docker-test  # Build and health-check MCP containers
```

---

## Project Structure

```text
deep-research-agent/
├── agent/                  # LangGraph StateGraph, state models, resilience & middleware
│   ├── graph.py            # StateGraph definition with HybridSqliteSaver + HITL interrupt
│   ├── state.py            # Pydantic models + TypedDict ResearchState
│   ├── budget_guard.py     # Iteration and USD cost guardrails
│   ├── circuit_breaker.py  # Async-safe circuit breakers per tool
│   ├── retry_policy.py     # Per-tool retry + graceful degradation policies
│   ├── middleware/         # Prompt injection sanitizer + PII redaction filter
│   ├── nodes/              # classifier, planner, supervisor, sub-agents, critic, synthesizer, writer
│   └── prompts/            # YAML prompt templates
├── api/main.py             # FastAPI gateway (SSE streaming, HITL approval, exports, health)
├── app/                    # Streamlit multi-page UI (research runner + trace explorer)
├── mcp_servers/            # Independent FastMCP SSE servers (web_search, arxiv, github)
├── config/                 # Pydantic Settings + YAML profile loader
├── observability/          # Async SQLite tracer + schema
├── evaluation/             # 6-dimension LLM-as-judge evaluator + benchmark runner
├── utils/                  # LLM factory, query cleaner, token callback, cost estimator, report formatter
├── tests/                  # Unit and integration tests (network-free)
└── docs/                   # Architecture, deployment, evaluation, safety, and ADR docs
```

---

## Documentation

| Document | Description |
|---|---|
| **[Architecture](docs/ARCHITECTURE.md)** | LangGraph workflow, MCP protocol, state management, and SSE API |
| **[Evaluation](docs/EVALUATION.md)** | LLM-as-judge rubric, grounding verification, and benchmark runner |
| **[Infrastructure](docs/INFRASTRUCTURE.md)** | Docker stack, retry policies, circuit breakers, PII filter, and budget guard |
| **[Deployment](docs/DEPLOYMENT.md)** | Local `uv` setup, Docker Compose, and container deployment |
| **[AI Safety](docs/SAFETY.md)** | Threat model, implemented defenses, and known residual risks |
| **[Design Decisions](docs/DESIGN_DECISIONS.md)** | Architectural tradeoffs and rationale |
| **[Contributing](CONTRIBUTING.md)** | Development setup, architectural invariants, and checks |

---

## License

This project is licensed under the [MIT License](LICENSE).

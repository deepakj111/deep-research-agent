# Deployment Guide

This guide covers running **DeepResearch Agent** locally, via Docker Compose, or as containers on a managed runtime.

---

## 1. Local Development (Without Docker)

Run the three MCP servers, the FastAPI backend, and the Streamlit UI in separate terminals:

```bash
# Install dependencies
uv sync --dev
cp .env.example .env  # fill in API keys

# Terminals 1–3: MCP tool servers
cd mcp_servers/web_search && uv run python server.py
cd mcp_servers/arxiv && uv run python server.py
cd mcp_servers/github && uv run python server.py

# Terminal 4: FastAPI agent gateway
uv run uvicorn api.main:app --host 0.0.0.0 --port 8080 --reload

# Terminal 5: Streamlit frontend
uv run streamlit run app/streamlit_app.py --server.port 8501
```

---

## 2. Docker Compose Stack (Recommended)

`docker-compose.yml` orchestrates all 5 services with health checks, memory limits, and persistent SQLite bind mounts:

```bash
# Production build & run
make run

# Hot-reload development overrides
make dev
```

Exposed services:
- **Streamlit UI**: `http://localhost:8501`
- **FastAPI Gateway**: `http://localhost:8080` (`/health`, `/health/deep`, `/docs`)
- **MCP Servers**: Ports `8001` (web search), `8002` (arXiv), `8003` (GitHub)

### Verify Service Health

```bash
curl -f http://localhost:8080/health
curl -f http://localhost:8080/health/deep
```

---

## 3. Containerized Cloud Deployment

Because the API gateway, Streamlit frontend, and each MCP server ship with standalone `Dockerfile`s, you can deploy each service to any container platform (e.g. Google Cloud Run, Fly.io, ECS) by:

1. Building and pushing the 5 images (`Dockerfile`, `app/Dockerfile`, `mcp_servers/*/Dockerfile`).
2. Injecting environment variables via your platform's secret manager (`OPENAI_API_KEY` or `GOOGLE_CLOUD_PROJECT`, `TAVILY_API_KEY`, `GITHUB_TOKEN`, `MCP_JWT_SECRET`).
3. Pointing `WEB_SEARCH_MCP_URL`, `ARXIV_MCP_URL`, `GITHUB_MCP_URL`, and `AGENT_API_URL` to the deployed service URLs.

> **Scaling note:** Checkpointing (`HybridSqliteSaver`) and observability (`ResearchTracer`) use local SQLite files in WAL mode, which is ideal for single-instance deployments. Horizontal multi-replica scaling of the agent API requires replacing SQLite with an external database backend.

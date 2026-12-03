# Contributing to DeepResearch Agent

Contributions and feedback are welcome. Please ensure changes keep the test suite fast, deterministic, and aligned with the project's architecture.

---

## Development Setup

The project uses [uv](https://docs.astral.sh/uv/) for dependency management and requires **Python 3.11**.

```bash
git clone https://github.com/deepakj111/deep-research-agent.git
cd deep-research-agent
uv sync --dev
cp .env.example .env
uv run pre-commit install
```

---

## Architectural Invariants

1. **Reducer Safety in Parallel Fan-Out**: Concurrent sub-agents append results via `Annotated[list[...], operator.add]` (`findings`, `error_log`, `thought_log`). Never mutate shared lists in place across parallel nodes.
2. **Network-Free Unit Tests**: Tests under `tests/unit/` must mock external MCP servers, HTTP calls, and LLM clients so the suite runs offline without API keys.
3. **Safety Boundaries**:
   - User queries pass through `agent/middleware/input_sanitizer.py` in the classifier node.
   - Tool responses are scrubbed via `agent/middleware/pii_filter.py` before entering graph state.
   - Report citations are cross-referenced against retrieved sources in `agent/nodes/writer.py`.
4. **Non-Fatal Observability**: Logging or SQLite tracer errors must never fail a research run (`contextlib.suppress(Exception)` and `ResearchTracer._safe`).

---

## Quality Gates

Run all local checks before opening a PR:

```bash
make test      # pytest with coverage
make lint      # ruff check, ruff format --check, mypy
make security  # uv audit + bandit
```

CI runs these checks automatically via `.github/workflows/ci.yml`, `security.yml`, and `secrets-check.yml`.

---

## PR Checklist

- [ ] Unit tests added or updated under `tests/unit/`.
- [ ] `make test` passes offline with zero external API calls.
- [ ] `make lint` passes cleanly (`ruff` + `mypy`).
- [ ] Any state or API changes are reflected in `docs/ARCHITECTURE.md`.

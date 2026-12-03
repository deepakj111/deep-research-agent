# Design Decisions

This document records the key architectural and implementation tradeoffs made during the development of the DeepResearch Agent. Each decision includes the options considered, the rationale for the chosen approach, and the tradeoffs accepted.

---

## Table of Contents

- [1. Parallel Fan-Out vs Sequential Agent Execution](#1-parallel-fan-out-vs-sequential-agent-execution)
- [2. LiteLLM Pricing Data Without the LiteLLM Package](#2-litellm-pricing-data-without-the-litellm-package)
- [3. Regex PII Filter vs NER-Based Approach](#3-regex-pii-filter-vs-ner-based-approach)
- [4. HybridSqliteSaver vs PostgreSQL Checkpointer](#4-hybridsqlitesaver-vs-postgresql-checkpointer)
- [5. Query Decomposition Strategy Selection](#5-query-decomposition-strategy-selection)
- [6. Single-Model Synthesis with Fallback vs Multi-Model Consensus](#6-single-model-synthesis-with-fallback-vs-multi-model-consensus)
- [7. Custom SQLite Tracer vs OpenTelemetry](#7-custom-sqlite-tracer-vs-opentelemetry)
- [8. HITL Interrupt Placement](#8-hitl-interrupt-placement)
- [9. MCP over SSE vs Direct Function Calls](#9-mcp-over-sse-vs-direct-function-calls)
- [10. Grounding Verification Strategy](#10-grounding-verification-strategy)

---

## 1. Parallel Fan-Out vs Sequential Agent Execution

**Decision**: Targeted parallel fan-out using LangGraph's `Send` API across selected source agents (`web_agent`, `arxiv_agent`, `github_agent`).

### Options Considered

| Option | Description |
|---|---|
| **A. Sequential** | Process each subquestion serially through web → arXiv → GitHub |
| **B. Parallel per source** | Fan out to 3 agents per subquestion, process subquestions sequentially |
| **C. Full parallel (chosen)** | Fan out all subquestions to all agents simultaneously using `Send()` |

### Rationale

Because MCP tool calls are I/O-bound (network requests to external APIs), fanning out sub-questions concurrently reduces wall-clock latency to roughly the slowest single external call rather than the sum of all calls.

### Tradeoffs Accepted

- **Higher concurrent API load**: Requires a semaphore (`agent_max_concurrency=10`) to avoid rate limiting from Tavily, GitHub, and arXiv APIs
- **State complexity**: The `Annotated[list[ResearchFindings], operator.add]` reducer is needed to safely merge concurrent results without write races
- **Non-deterministic ordering**: Findings arrive in response-time order, not subquestion order; the synthesizer normalizes and deduplicates sources before synthesis

---

## 2. LiteLLM Pricing Data Without the LiteLLM Package

**Decision**: Fetch LiteLLM's community-maintained pricing JSON directly from GitHub and cache locally, without ever `import litellm`.

### Options Considered

| Option | Description |
|---|---|
| **A. Hardcoded pricing dict** | Manually maintain a dictionary of model prices |
| **B. `pip install litellm`** | Use litellm as a runtime dependency |
| **C. Fetch pricing JSON directly (chosen)** | Download the community JSON, cache locally, never import litellm |

### Rationale

Option B was rejected to keep the dependency footprint minimal and avoid version-pinning conflicts with LangGraph/Pydantic, import-time network side effects in CI, and unnecessary transitive packages when we only need token pricing lookup.

Option A was rejected because manually maintaining prices for 2,600+ models is infeasible and will drift.

### Tradeoffs Accepted

- **Network dependency on first call**: The first `estimate_cost()` call may hit the network (10s timeout). Mitigated by 7-day local disk cache and stale-cache fallback.
- **No litellm routing features**: We only use pricing data, not litellm's model routing, load balancing, or provider abstraction.

---

## 3. Regex PII Filter vs NER-Based Approach

**Decision**: Compiled regex patterns for known PII formats (SSN, CC, email, phone, IP).

### Options Considered

| Option | Description |
|---|---|
| **A. Regex patterns (chosen)** | Compiled regex for well-known PII formats |
| **B. spaCy NER pipeline** | Named Entity Recognition to detect PII including names and addresses |
| **C. Microsoft Presidio** | Full PII detection framework with configurable recognizers |

### Rationale

Options B and C provide superior coverage (especially for names and unstructured addresses) but introduce significant dependencies and latency. Presidio adds spaCy, the en_core_web_lg model (~500MB), and multiple transitive dependencies. Each PII scan would add ~50ms of latency per text field.

The regex approach was chosen for:
- **Zero additional dependencies**: No NLP model downloads required
- **Sub-millisecond latency**: Compiled regex patterns are negligibly fast
- **Predictability**: Exact pattern matching is deterministic and easy to test
- **Audit clarity**: The redaction count per pattern type is unambiguous

### Tradeoffs Accepted

- **Limited coverage**: Names, physical addresses, and non-US identifiers are not detected
- **False positives on numbers**: The credit card regex may match legitimate long numbers (e.g., product IDs)
- **No contextual understanding**: Regex cannot distinguish between "John Smith" as PII vs as a topic of research

### Future Consideration

For enterprise deployment, Presidio integration is planned as a P1 safety enhancement (see `docs/SAFETY.md`).

---

## 4. HybridSqliteSaver vs PostgreSQL Checkpointer

**Decision**: Custom `HybridSqliteSaver` wrapping both sync and async SQLite access in WAL mode.

### Options Considered

| Option | Description |
|---|---|
| **A. `SqliteSaver` (sync only)** | LangGraph's built-in sync SQLite saver |
| **B. `AsyncSqliteSaver` (async only)** | LangGraph's async SQLite saver |
| **C. `PostgresSaver`** | PostgreSQL-backed checkpointer for production scale |
| **D. HybridSqliteSaver (chosen)** | Custom wrapper supporting both sync and async interfaces |

### Rationale

The LangGraph graph requires both sync and async checkpoint access:
- **Sync**: `graph.get_state()` and `graph.update_state()` in the FastAPI endpoints
- **Async**: `graph.ainvoke()` and `graph.astream_events()` in the SSE streaming pipeline

Option A fails in async contexts. Option B fails in sync contexts. Option C requires a PostgreSQL server, which adds deployment complexity for a portfolio project.

The hybrid approach initializes each backend lazily on first use and uses WAL mode for concurrent read/write safety.

### Tradeoffs Accepted

- **Operational complexity**: Two SQLite connections (sync + async) to the same file requires WAL mode for correctness
- **Not horizontally scalable**: SQLite is single-node. For multi-instance deployment, PostgreSQL would be required.
- **Custom code maintenance**: ~60 lines of wrapper code that must track LangGraph's checkpoint API changes

---

## 5. Query Decomposition Strategy Selection

**Decision**: Configurable strategies (`breadth-first`, `depth-first`, `hypothesis-driven`) in `agent/nodes/planner.py`, selected via the research profile (`config/profiles/deep.yaml`).

### Strategy Comparison

| Strategy | Best For | Subquestion Generation |
|---|---|---|
| **Breadth-first** | Broad surveys, landscape analysis | N independent, parallel questions covering all aspects |
| **Depth-first** | Deep technical investigation | 1 core question → follow-up based on findings → drill deeper |
| **Hypothesis-driven** | Controversial or comparative topics | 1 hypothesis + 2 supporting + 2 opposing questions |

### Rationale

A single decomposition strategy cannot serve all query types effectively. Breadth-first works well for "landscape of X" queries but produces shallow results for narrow technical questions. Depth-first produces deep results but misses breadth. Hypothesis-driven is ideal for comparative queries but adds unnecessary complexity for straightforward factual queries.

The strategy is selected by the research profile (`config/profiles/`), not dynamically by the classifier, because the classifier's difficulty label (narrow/broad/ambiguous) maps poorly to decomposition strategy. A "broad" query may benefit from either breadth-first or hypothesis-driven depending on the domain.

### Tradeoffs Accepted

- **No dynamic strategy switching**: The strategy is fixed for the entire run. An adaptive system could switch from breadth to depth mid-run based on critic feedback.
- **Profile-coupled**: Strategy selection is tied to profiles rather than being independently configurable.

---

## 6. Single-Model Synthesis with Fallback vs Multi-Model Consensus

**Decision**: Primary model synthesis with automatic fallback to secondary model on failure.

### Options Considered

| Option | Description |
|---|---|
| **A. Single model, no fallback** | One LLM call; fail on error |
| **B. Multi-model consensus** | Run 2+ models concurrently, merge outputs, detect disagreements |
| **C. Primary + fallback (chosen)** | Try primary model; fall back to secondary on error/timeout |

### Rationale

Option B (multi-model consensus) was the initial design and produces higher-quality reports through disagreement detection. However, it was refactored to Option C because:
1. **Cost**: Running two LLM synthesis calls doubles the most expensive node (~60% of total run cost)
2. **Latency**: Concurrent synthesis still requires both calls to complete before merging
3. **Complexity**: Merging two structured reports with disagreement tracking is non-trivial and error-prone
4. **Diminishing returns**: When both models are from the same provider (OpenAI), disagreement rates are low

Option A was rejected because synthesis is the most critical node — a single failure should not discard all research findings.

### Tradeoffs Accepted

- **No inter-model disagreement detection**: The `model_disagreements` field in `ReportOutput` is populated by the single model's own assessment, not by comparing two independent syntheses
- **Reduced diversity**: A single-model synthesis may miss perspectives that a different model would surface
- **Same-provider fallback by default**: Both `default_model` and `secondary_model` default to the same model unless overridden in `.env`; configuring a separate provider/model increases resilience.

---

## 7. Custom SQLite Tracer vs OpenTelemetry

**Decision**: Custom async-safe SQLite tracer with purpose-built schema.

### Options Considered

| Option | Description |
|---|---|
| **A. LangSmith only** | Use LangChain's managed tracing platform |
| **B. OpenTelemetry + Jaeger/Prometheus** | Industry-standard distributed tracing |
| **C. Custom SQLite tracer (chosen)** | Purpose-built, self-contained tracer with no external dependencies |

### Rationale

LangSmith (Option A) provides excellent LangChain-specific tracing but is a managed SaaS service — it requires network connectivity, has cost implications, and cannot store custom metrics (evaluation scores, per-tool stats).

OpenTelemetry (Option B) is the industry standard but requires a collector service (Jaeger/Zipkin), adds significant dependency weight, and the LangChain OTel integration was immature at project inception.

The custom tracer (Option C) was chosen for:
- **Zero external dependencies**: No collector service, no network requirement
- **Custom schema**: Tables designed specifically for agent observability (runs, tool_calls, node_executions, eval_scores)
- **Self-contained**: The entire observability system is a single SQLite file
- **Non-fatal by design**: The `_safe()` wrapper ensures tracing never crashes the agent

### Tradeoffs Accepted

- **Non-standard**: Other teams cannot query our traces with standard OTel tooling
- **Single-node**: SQLite is not suitable for distributed multi-instance deployments
- **No real-time dashboards**: Requires custom queries vs Grafana/Jaeger's built-in UIs

---

## 8. HITL Interrupt Placement

**Decision**: `interrupt_before=["supervisor"]` — pause after the planner generates subquestions, before the supervisor dispatches agents.

### Options Considered

| Option | Description |
|---|---|
| **A. Before planner** | Pause before the planner runs; user cannot see proposed questions |
| **B. Before supervisor (chosen)** | Pause after planner generates questions; user reviews and edits before dispatch |
| **C. Before synthesizer** | Pause after all research is done; user reviews findings before synthesis |

### Rationale

Option B provides the optimal balance between user control and latency:
- The user sees the proposed subquestions and can edit them before any API cost is incurred for research
- The classifier and planner run quickly, so the pause point is reached before expensive search fan-out begins
- Editing subquestions gives meaningful control over the research direction

Option A was rejected because it gives the user no context for approval — they would see only the raw query. Option C was rejected because by that point, all API costs have been incurred and the user's ability to influence the research direction is minimal.

### Follow-up Iteration Behavior

On subsequent iterations (triggered by the critic's "continue" decision), the HITL interrupt is **auto-bypassed**. This is intentional — requiring human approval on every iteration would make the system unusable for deep research profiles with multiple iterations.

---

## 9. MCP over SSE vs Direct Function Calls

**Decision**: FastMCP servers as independent microservices communicating over HTTP/SSE.

### Options Considered

| Option | Description |
|---|---|
| **A. Direct Python function calls** | Import and call tool functions directly in the agent process |
| **B. MCP over stdio** | Run tools as subprocess with JSON-RPC over stdin/stdout |
| **C. MCP over SSE (chosen)** | Run tools as independent HTTP services with SSE transport |

### Rationale

Option A is simplest but couples the agent to all tool dependencies (Tavily SDK, GitHub API client, XML parser). A Tavily update would require redeploying the entire agent.

Option B (stdio) is the original MCP transport but requires subprocess management and doesn't support concurrent connections well.

Option C (SSE) was chosen for:
- **Independent scaling**: Each MCP server can be scaled, updated, and restarted independently
- **Language agnostic**: MCP servers could be rewritten in any language without agent changes
- **Docker-native**: Each server is a separate container with its own health check, memory limit, and restart policy
- **Caching isolation**: Each server manages its own SQLite cache without interfering with the agent's state

### Tradeoffs Accepted

- **Network latency**: Each tool call adds ~5-10ms of network overhead vs in-process calls
- **Deployment complexity**: 5 services vs 1 monolith
- **Connection management**: MCP client connections must handle reconnection, timeouts, and auth token refresh

---

## 10. Grounding Verification Strategy

**Decision**: URL and fuzzy title matching against actually-retrieved sources in the writer node.

### Options Considered

| Option | Description |
|---|---|
| **A. No verification** | Trust the LLM's citations as-is |
| **B. URL-only matching** | Check if cited URLs were actually fetched |
| **C. URL + fuzzy title matching (chosen)** | Check URLs and substring-match titles against retrieved sources |
| **D. Semantic similarity** | Embed claims and sources, verify cosine similarity > threshold |

### Rationale

Option A leaves citations unverified and risks fabricated links in generated reports. Option D would add embedding latency and cost to every run.

Option C provides a good accuracy/cost tradeoff:
- URL matching catches fabricated links (the most dangerous hallucination type)
- Fuzzy title matching catches cases where the LLM reformats a title slightly
- The `len(rt) > 5` guard prevents trivially short titles from causing false matches

### Tradeoffs Accepted

- **Partial match false positives**: A title like "AI" would match any retrieved source containing "AI"
- **URL-only false negatives**: If the LLM cites a legitimate source that was retrieved but with a slightly different URL (e.g., `http` vs `https`, trailing slash), the grounding check fails
- **No claim-level verification**: The check verifies citation existence, not whether the cited source actually supports the specific claim

# Evaluation Pipeline

This document describes the automated evaluation and benchmarking pipeline in `evaluation/` used to measure research report quality.

---

## Overview

The evaluation pipeline combines:
1. **LLM-as-Judge Scoring (`evaluation/evaluator.py`)**: Scores each completed `ReportOutput` across 6 dimensions (`0.0–5.0` each), normalized to `[0.0, 1.0]`.
2. **Deterministic Grounding Rate (`compute_grounding_rate`)**: Zero-cost check verifying the proportion of key-finding citations that match retrieved source URLs or titles.
3. **CI Benchmark Runner (`evaluation/run_benchmark.py`)**: Executes queries from `evaluation/benchmark_queries.json`, writes a Markdown summary report, logs scores to SQLite, and exits non-zero if the mean score falls below `--fail-below`.

---

## LLM-as-Judge Evaluator

**File**: `evaluation/evaluator.py`

Uses `settings.evaluator_model` (`settings.evaluator_provider`) via `utils.llm_factory.get_chat_model` with `temperature=0.0` and structured output (`EvalScores`).

### Scoring Rubric (0.0 – 5.0 per dimension)

| Dimension | What It Measures |
|---|---|
| **Faithfulness** | Claims are supported by retrieved sources without unsupported leaps |
| **Answer Relevancy** | Report directly and thoroughly addresses the user's query |
| **Source Coverage** | Appropriate use of web, arXiv, and GitHub sources |
| **Citation Accuracy** | Inline citations link to sources actually retrieved during the run |
| **Hallucination Check** | Absence of fabricated facts, benchmarks, or invented URLs (`5.0` = none) |
| **Coherence** | Clear structure, non-repetitive prose, logical flow |

$$\text{Normalized Average} = \frac{\text{sum of 6 dimension scores}}{30.0} \in [0.0, 1.0]$$

### Implementation Safeguards

- **Lazy LLM construction**: `_get_eval_llm()` is cached with `@functools.lru_cache(maxsize=1)` so test collection does not require live API credentials.
- **Prompt bounds**: Reports are truncated at 12,000 characters and retrieved sources are capped at 40 entries before evaluation.
- **Hard timeout**: Calls are bounded by `settings.evaluator_timeout_seconds` (90s default).

---

## Deterministic Grounding Verification

`compute_grounding_rate(report)` checks every citation attached to `report.key_findings` against `report.sources` by normalized URL or title match, returning a ratio in `[0.0, 1.0]`.

---

## Benchmark Dataset & Runner

**Dataset**: `evaluation/benchmark_queries.json` (10 curated queries across Physics, Biology, AI, Hardware, Robotics, and Security).

```bash
# Quick check (first 3 queries)
uv run python evaluation/run_benchmark.py --queries 3 --profile deep

# Full suite with quality gate
uv run python evaluation/run_benchmark.py --profile deep --fail-below 0.75

# Single query by ID
uv run python evaluation/run_benchmark.py --query-id q01
```

### Two-Phase Graph Execution

Because the graph compiles with `interrupt_before=["supervisor"]`, `run_benchmark.py` runs:
1. `graph.ainvoke(initial_state)` — runs classifier + planner and pauses at the HITL boundary.
2. `graph.ainvoke(None)` — auto-approves the plan and runs supervisor through writer.

Results are written to `evaluation/results/benchmark_{profile}_{timestamp}.md` and persisted to SQLite via `tracer.log_eval_scores()`.

---

## CI Integration

**File**: `.github/workflows/eval.yml`

Triggered manually (`workflow_dispatch`) or weekly on Sunday at 10:00 UTC (to avoid spending LLM/API credits on every commit). It boots the Docker Compose stack, waits for health checks, runs `evaluation/run_benchmark.py`, and uploads results as workflow artifacts.

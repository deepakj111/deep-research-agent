# agent/nodes/supervisor.py
import re

from langgraph.types import Command, Send

from agent.state import ResearchState

_ARXIV_KEYWORDS = {
    "paper",
    "arxiv",
    "academic",
    "theory",
    "model",
    "architecture",
    "benchmark",
    "survey",
    "algorithm",
    "method",
    "study",
    "publication",
    "citation",
    "theorem",
    "proof",
    "journal",
    "experiment",
    "novel",
}

_GITHUB_KEYWORDS = {
    "code",
    "repo",
    "github",
    "library",
    "framework",
    "implementation",
    "package",
    "sdk",
    "tool",
    "repository",
    "software",
    "open-source",
    "git",
    "script",
    "module",
    "api",
    "pip",
}


def _matches_keywords(text: str, keywords: set[str]) -> bool:
    tokens = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()))
    return bool(tokens & keywords)


async def run(state: ResearchState) -> dict | Command:
    subquestions = state.get("subquestions", [])
    total = len(subquestions)

    if total == 0:
        return Command(goto="critic")

    relevant_sources = state.get("relevant_sources", ["web", "arxiv", "github"])
    payload_base = {
        "profile": state.get("profile", "deep"),
        "run_id": state.get("run_id", ""),
    }

    # Adaptive source allocation:
    # If this is a follow-up iteration (iteration > 0), inspect prior yields.
    # If a source yielded 0 results previously, reallocate its query capacity to web search.
    findings = state.get("findings", [])
    meta = state.get("run_metadata")
    iteration = meta.iteration_count if meta else 0

    active_sources = set(relevant_sources)
    reallocations: list[str] = []

    if iteration > 0 and findings and len(active_sources) > 1:
        prev_papers = sum(len(f.papers) for f in findings)
        prev_repos = sum(len(f.repos) for f in findings)
        prev_web = sum(len(f.web_results) for f in findings)

        if "arxiv" in active_sources and prev_papers == 0 and prev_web > 0:
            active_sources.remove("arxiv")
            reallocations.append(
                "arXiv yielded 0 papers in prior iteration → reallocated to web search"
            )

        if "github" in active_sources and prev_repos == 0 and prev_web > 0:
            active_sources.remove("github")
            reallocations.append(
                "GitHub yielded 0 repos in prior iteration → reallocated to web search"
            )

    sends = []
    arxiv_assigned = False
    github_assigned = False

    for subquestion in subquestions:
        # Web agent processes all subquestions if web source is enabled
        if "web" in active_sources or not active_sources:
            sends.append(Send("web_agent", {**payload_base, "subquestions": [subquestion]}))

        # Arxiv agent processes academic subquestions (or all if arxiv is sole source)
        if "arxiv" in active_sources and (
            list(active_sources) == ["arxiv"] or _matches_keywords(subquestion, _ARXIV_KEYWORDS)
        ):
            sends.append(Send("arxiv_agent", {**payload_base, "subquestions": [subquestion]}))
            arxiv_assigned = True

        # GitHub agent processes code/repo subquestions (or all if github is sole source)
        if "github" in active_sources and (
            list(active_sources) == ["github"] or _matches_keywords(subquestion, _GITHUB_KEYWORDS)
        ):
            sends.append(Send("github_agent", {**payload_base, "subquestions": [subquestion]}))
            github_assigned = True

    # Fallback: if arxiv/github are active but no subquestion matched keywords,
    # route the first subquestion to ensure requested sources are queried.
    if "arxiv" in active_sources and not arxiv_assigned and subquestions:
        sends.append(Send("arxiv_agent", {**payload_base, "subquestions": [subquestions[0]]}))
    if "github" in active_sources and not github_assigned and subquestions:
        sends.append(Send("github_agent", {**payload_base, "subquestions": [subquestions[0]]}))

    if not sends:
        sends.append(Send("web_agent", {**payload_base, "subquestions": [subquestions[0]]}))

    thought_entries = []
    if reallocations:
        thought_entries.append(
            f"[Supervisor] Adaptive dynamic source allocation: {'; '.join(reallocations)}"
        )
    thought_entries.append(
        f"[Supervisor] Targeted routing: {total} subquestions → {len(sends)} targeted tasks "
        f"across sources ({', '.join(sorted(active_sources))})."
    )

    return Command(
        goto=sends,
        update={"thought_log": thought_entries},
    )

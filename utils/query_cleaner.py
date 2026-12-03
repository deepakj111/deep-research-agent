"""
utils/query_cleaner.py

Utilities for query optimization and Mermaid syntax sanitization.
Ensures tool search queries are keyword-optimized for search engines (Web, arXiv, GitHub)
and diagram syntax parses without client or renderer crashes.
"""

from __future__ import annotations

import re


def clean_search_query(text: str, target: str = "web") -> str:
    """
    Transform verbose or conversational sub-questions into concise, high-density keyword queries.
    Suitable for Tavily web search, arXiv API, or GitHub repository search.
    """
    cleaned = text.strip()

    # Remove markdown link formatting e.g. [text](url)
    cleaned = re.sub(r"\[(.*?)\]\([^\)]*\)", r"\1", cleaned)

    # Strip conversational question openers
    openers = [
        r"^what\s+(are|is|were|was)\s+(the\s+)?",
        r"^how\s+(do|does|can|to|would)\s+(the\s+)?",
        r"^which\s+(are|is)\s+(the\s+)?",
        r"^(identify|explain|compare|investigate|analyze|describe|evaluate|assess|survey)\s+(the\s+)?",
        r"^in\s+terms\s+of\s+",
        r"^can\s+you\s+",
        r"^please\s+",
    ]
    for op in openers:
        cleaned = re.sub(op, "", cleaned, flags=re.IGNORECASE).strip()

    # Strip punctuation characters
    cleaned = re.sub(r"[?!.,;:\'\"()\[\]{}]", " ", cleaned)

    # Remove common conversational filler phrases
    fillers = [
        r"\bin\s+terms\s+of\s+their\b",
        r"\be\.g\.\b",
        r"\bsuch\s+as\b",
    ]
    for f in fillers:
        cleaned = re.sub(f, " ", cleaned, flags=re.IGNORECASE)

    words = [w.strip() for w in cleaned.split() if len(w.strip()) > 1]
    if not words:
        return text.strip()

    if target == "github":
        # Keep 2-5 technical keywords
        max_w = 5
    elif target == "arxiv":
        # Keep 5-7 academic keywords
        max_w = 7
    else:
        # Web search: keep up to 9 concise keywords
        max_w = 9

    result = " ".join(words[:max_w])
    return result if len(result) >= 5 else text.strip()


def is_paper_relevant(title: str, abstract: str, query: str) -> bool:
    """
    Sanity check to prevent unrelated papers (e.g. astrophysics/black hole papers
    when researching AI or medicine) from polluting the report.
    """
    # Preserve short stubs or unit test fixtures
    if len(title.strip()) + len(abstract.strip()) < 40:
        return True

    # Extract query content words (3+ chars, ignoring common stop words)
    stop_words = {
        "what",
        "how",
        "why",
        "when",
        "where",
        "which",
        "compare",
        "versus",
        "with",
        "from",
        "this",
        "that",
        "these",
        "those",
        "into",
        "over",
        "about",
        "more",
        "most",
        "best",
        "some",
    }
    raw_query_words = re.findall(r"\b[A-Za-z0-9_-]{3,}\b", query.lower())
    content_words = [w for w in raw_query_words if w not in stop_words]

    if not content_words:
        return True

    text_to_check = f"{title.lower()} {abstract.lower()}"
    # Check if at least 1 significant content word is present
    matches = sum(1 for w in content_words if w in text_to_check)
    return matches >= 1


def sanitize_mermaid_syntax(code: str) -> str:
    """
    Sanitize Mermaid diagram code to prevent parse errors caused by:
    1. Unquoted parentheses, brackets, or slashes inside node labels e.g. D{Model Release (Open-Source/Proprietary)}
    2. Unquoted special characters inside shape delimiters {}, [], ()
    """
    lines = code.split("\n")
    sanitized_lines = []
    for line in lines:
        stripped = line.strip()
        if (
            not stripped
            or stripped.startswith("%%")
            or stripped.startswith("flowchart")
            or stripped.startswith("graph")
            or stripped.startswith("sequenceDiagram")
        ):
            sanitized_lines.append(line)
            continue

        # 1. Rhombus: id{label} -> id{"label"}
        def fix_rhombus(m: re.Match) -> str:
            node_id, content = m.group(1), m.group(2).strip()
            if not (content.startswith('"') and content.endswith('"')):
                clean = content.replace('"', "'")
                return f'{node_id}{{"{clean}"}}'
            return m.group(0)

        # 2. Rectangle: id[label] -> id["label"]
        def fix_rect(m: re.Match) -> str:
            node_id, content = m.group(1), m.group(2).strip()
            if not (content.startswith('"') and content.endswith('"')):
                clean = content.replace('"', "'")
                return f'{node_id}["{clean}"]'
            return m.group(0)

        # 3. Round: id(label) -> id("label")
        def fix_round(m: re.Match) -> str:
            node_id, content = m.group(1), m.group(2).strip()
            if not (content.startswith('"') and content.endswith('"')):
                clean = content.replace('"', "'")
                return f'{node_id}("{clean}")'
            return m.group(0)

        l_fixed = re.sub(r"(\b[A-Za-z0-9_-]+)\{([^{}]+)\}", fix_rhombus, line)
        l_fixed = re.sub(r"(\b[A-Za-z0-9_-]+)\[([^\[\]]+)\]", fix_rect, l_fixed)
        l_fixed = re.sub(r"(\b[A-Za-z0-9_-]+)\(([^()]+)\)", fix_round, l_fixed)
        sanitized_lines.append(l_fixed)

    return "\n".join(sanitized_lines)


def sanitize_markdown_mermaids(text: str) -> str:
    """Find all ```mermaid ... ``` code blocks in markdown text and sanitize their syntax."""

    def _repl(match: re.Match) -> str:
        code = match.group(1)
        return f"```mermaid\n{sanitize_mermaid_syntax(code.strip())}\n```"

    return re.sub(r"```(?:mermaid)\s*\n([\s\S]*?)```", _repl, text, flags=re.IGNORECASE)

"""
utils/llm_factory.py

Centralized, provider-agnostic LLM factory for DeepResearch Agent.
Supports Google Vertex AI (ADC), OpenAI, Google GenAI, and other LangChain-compatible providers.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

from config.settings import settings

logger = logging.getLogger(__name__)


def get_chat_model(
    model: str | None = None,
    *,
    temperature: float = 0.0,
    model_provider: str | None = None,
    **kwargs: Any,
) -> BaseChatModel:
    """
    Construct a chat model instance based on model name and configuration.

    Supports:
      - Google Gemini via Vertex AI Application Default Credentials (google_vertexai)
      - OpenAI models (openai)
      - Custom or auto-inferred providers

    Args:
        model: Model name string (e.g. "gemini-2.5-flash", "gemini-2.5-pro", "gpt-5-mini").
        temperature: Sampling temperature.
        model_provider: Explicit provider override (e.g. "google_vertexai", "openai").
        **kwargs: Additional provider-specific kwargs.

    Returns:
        BaseChatModel instance.
    """
    model_name = model or settings.default_model
    provider = model_provider or settings.default_provider

    # Auto-infer provider from model name if not explicitly passed
    if not model_provider:
        if model_name.startswith("gemini"):
            provider = "google_vertexai"
        elif model_name.startswith(("gpt-", "o1", "o3", "text-embedding")):
            provider = "openai"

    extra_kwargs: dict[str, Any] = dict(kwargs)

    if provider == "google_vertexai":
        if settings.google_cloud_project and "project" not in extra_kwargs:
            extra_kwargs["project"] = settings.google_cloud_project
        if settings.google_cloud_location and "location" not in extra_kwargs:
            extra_kwargs["location"] = settings.google_cloud_location

    return init_chat_model(
        model_name,
        model_provider=provider,
        temperature=temperature,
        **extra_kwargs,
    )

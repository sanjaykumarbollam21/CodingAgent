"""Centralized BYOK provider registry, credential validation, and model factory."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import langchain.chat_models as _lcm

ProviderId = Literal["gemini", "openai", "openrouter", "anthropic"]

DEFAULT_PROVIDER: ProviderId = "gemini"
DEFAULT_GEMINI_MODEL = "google_genai:gemini-3.5-flash-lite"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_TIMEOUT_SECONDS: float = 60.0
DEFAULT_PROVIDER_MAX_RETRIES: int = 0


@dataclass(frozen=True)
class ProviderSpec:
    """Metadata describing a supported AI model provider."""

    provider_id: ProviderId
    display_name: str
    env_var: str
    langchain_provider: str
    default_model: str


PROVIDER_SPECS: dict[ProviderId, ProviderSpec] = {
    "gemini": ProviderSpec(
        provider_id="gemini",
        display_name="Google Gemini",
        env_var="GOOGLE_API_KEY",
        langchain_provider="google_genai",
        default_model=DEFAULT_GEMINI_MODEL,
    ),
    "openai": ProviderSpec(
        provider_id="openai",
        display_name="OpenAI",
        env_var="OPENAI_API_KEY",
        langchain_provider="openai",
        default_model="gpt-4o-mini",
    ),
    "openrouter": ProviderSpec(
        provider_id="openrouter",
        display_name="OpenRouter",
        env_var="OPENROUTER_API_KEY",
        langchain_provider="openai",
        default_model="openai/gpt-4o-mini",
    ),
    "anthropic": ProviderSpec(
        provider_id="anthropic",
        display_name="Anthropic",
        env_var="ANTHROPIC_API_KEY",
        langchain_provider="anthropic",
        default_model="claude-3-5-sonnet-latest",
    ),
}

_PROVIDER_ALIASES: dict[str, ProviderId] = {
    "gemini": "gemini",
    "google": "gemini",
    "google_genai": "gemini",
    "google-genai": "gemini",
    "openai": "openai",
    "openrouter": "openrouter",
    "anthropic": "anthropic",
    "claude": "anthropic",
}


def normalize_provider(raw_provider: str | None) -> ProviderId:
    """Normalize a provider name/alias to a canonical ProviderId."""
    if raw_provider is None:
        return DEFAULT_PROVIDER
    if not isinstance(raw_provider, str):
        raise TypeError("Provider name must be a string.")
    cleaned = raw_provider.strip().lower()
    if not cleaned:
        return DEFAULT_PROVIDER
    canonical = _PROVIDER_ALIASES.get(cleaned)
    if canonical is None:
        supported = ", ".join(PROVIDER_SPECS)
        raise ValueError(
            f"Unsupported provider '{raw_provider.strip()}'. Supported providers: {supported}."
        )
    return canonical


def resolve_provider_and_model(
    raw_provider: str | None = None,
    raw_model: str | None = None,
) -> tuple[ProviderId, str]:
    """Resolve canonical provider and model name, preserving Gemini defaults."""
    explicit_provider = (raw_provider or "").strip()
    cleaned_model = (raw_model or "").strip()

    if not explicit_provider and ":" in cleaned_model:
        prefix, _, _rest = cleaned_model.partition(":")
        if prefix.strip().lower() in _PROVIDER_ALIASES:
            provider = normalize_provider(prefix)
            return provider, cleaned_model

    provider = normalize_provider(explicit_provider or None)
    if explicit_provider and ":" in cleaned_model:
        prefix, _, _rest = cleaned_model.partition(":")
        if prefix.strip().lower() in _PROVIDER_ALIASES and normalize_provider(prefix) != provider:
            raise ValueError(
                f"Model '{cleaned_model}' specifies provider '{prefix.strip()}', "
                f"which conflicts with selected provider '{provider}'."
            )
    if not cleaned_model:
        return provider, PROVIDER_SPECS[provider].default_model
    return provider, cleaned_model


def validate_provider_api_key(provider: str | None, api_key: str | None) -> str:
    """Validate that the selected provider has a non-empty API key."""
    canonical = normalize_provider(provider)
    spec = PROVIDER_SPECS[canonical]
    cleaned = (api_key or "").strip() if isinstance(api_key, str) else ""
    if not cleaned:
        if canonical == "gemini":
            raise ValueError(
                "GOOGLE_API_KEY is missing. Set GOOGLE_API_KEY in .env or your "
                "environment (see .env.example)."
            )
        raise ValueError(
            f"{spec.env_var} is missing. Set {spec.env_var} in .env or your "
            f"environment to use provider '{canonical}'."
        )
    return cleaned


def _strip_provider_prefix(model_name: str, provider: ProviderId) -> str:
    if ":" in model_name:
        prefix, _, rest = model_name.partition(":")
        if (
            prefix.strip().lower() in _PROVIDER_ALIASES
            and rest.strip()
            and normalize_provider(prefix) == provider
        ):
            return rest.strip()
    return model_name.strip()


def create_chat_model(
    provider: str | None,
    model_name: str | None,
    api_key: str | None,
    *,
    init_fn: Callable[..., Any] | None = None,
    timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_PROVIDER_MAX_RETRIES,
) -> Any:
    """Construct a LangChain chat model for the selected provider and credentials."""
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise TypeError("timeout_seconds must be a positive finite number.")
    resolved_timeout = float(timeout_seconds)
    if not math.isfinite(resolved_timeout) or resolved_timeout <= 0:
        raise ValueError("timeout_seconds must be a positive finite number.")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer.")

    canonical, resolved_model = resolve_provider_and_model(provider, model_name)
    clean_key = validate_provider_api_key(canonical, api_key)
    spec = PROVIDER_SPECS[canonical]
    factory = init_fn if init_fn is not None else _lcm.init_chat_model

    try:
        if canonical == "gemini":
            target = (
                resolved_model
                if resolved_model.startswith("google_genai:")
                else f"google_genai:{_strip_provider_prefix(resolved_model, canonical)}"
            )
            return factory(
                target,
                api_key=clean_key,
                timeout=resolved_timeout,
                max_retries=max_retries,
            )

        bare_model = _strip_provider_prefix(resolved_model, canonical)
        if canonical == "openrouter":
            return factory(
                bare_model,
                model_provider="openai",
                api_key=clean_key,
                base_url=OPENROUTER_BASE_URL,
                request_timeout=resolved_timeout,
                max_retries=max_retries,
                max_tokens=8192,
            )

        if canonical == "anthropic":
            return factory(
                bare_model,
                model_provider=spec.langchain_provider,
                api_key=clean_key,
                default_request_timeout=resolved_timeout,
                max_retries=max_retries,
            )

        return factory(
            bare_model,
            model_provider=spec.langchain_provider,
            api_key=clean_key,
            request_timeout=resolved_timeout,
            max_retries=max_retries,
        )
    except ImportError as exc:
        raise RuntimeError(
            f"Provider '{canonical}' integration package is not installed ({exc}). "
            "Install project dependencies from requirements.txt."
        ) from exc

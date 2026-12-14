"""Build provider adapters for every provider that has an API key configured."""

import httpx

from app.config import Settings
from app.providers.base import Provider
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider


def build_providers(settings: Settings, http: httpx.AsyncClient) -> dict[str, Provider]:
    timeout = settings.provider_timeout_seconds
    providers: dict[str, Provider] = {}
    if settings.groq_api_key is not None:
        providers["groq"] = GroqProvider(
            settings.groq_api_key.get_secret_value(),
            http,
            base_url=settings.groq_base_url,
            timeout=timeout,
        )
    if settings.gemini_api_key is not None:
        providers["gemini"] = GeminiProvider(
            settings.gemini_api_key.get_secret_value(),
            http,
            base_url=settings.gemini_base_url,
            timeout=timeout,
        )
    return providers

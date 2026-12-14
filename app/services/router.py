"""Model routing: a gateway model name maps to a provider and that provider's model id.

Routes come from a YAML file (models.yaml) validated at startup.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.config import ConfigError
from app.providers.base import Provider
from app.services.pricing import Price, PriceTable

logger = logging.getLogger(__name__)

ProviderName = Literal["groq", "gemini"]


class ModelRoute(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: ProviderName
    model: str = Field(min_length=1)
    # Other gateway model names to try, in order, if this one fails.
    fallbacks: list[str] = []


class _ModelsFile(BaseModel):
    models: dict[str, ModelRoute] = Field(min_length=1)
    # provider -> provider model id -> price per 1M tokens
    prices: dict[ProviderName, dict[str, Price]] = {}

    @model_validator(mode="after")
    def _fallbacks_exist(self) -> Self:
        for name, route in self.models.items():
            for fallback in route.fallbacks:
                if fallback == name:
                    raise ValueError(f"model '{name}' cannot fall back to itself")
                if fallback not in self.models:
                    raise ValueError(f"model '{name}' falls back to unknown model '{fallback}'")
        return self


@dataclass(frozen=True)
class ModelsConfig:
    routes: dict[str, ModelRoute]
    prices: PriceTable


def load_models_file(path: Path) -> dict[str, ModelRoute]:
    """Only the routes from the models file."""
    return load_models_config(path).routes


def load_models_config(path: Path) -> ModelsConfig:
    """Read and validate the model routing file, or raise ConfigError."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"Model config {path} not found (set MODELS_CONFIG_PATH).") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"Model config {path} is not valid YAML: {exc}") from None
    try:
        parsed = _ModelsFile.model_validate(raw)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'models'}: "
            f"{err['msg'].removeprefix('Value error, ')}"
            for err in exc.errors()
        )
        raise ConfigError(f"Model config {path} is invalid: {problems}") from None
    return ModelsConfig(routes=parsed.models, prices=PriceTable(parsed.prices))


class UnknownModelError(Exception):
    def __init__(self, name: str, available: list[str]) -> None:
        super().__init__(name)
        self.name = name
        self.available = available


class ModelRouter:
    def __init__(self, routes: Mapping[str, ModelRoute], providers: Mapping[str, Provider]) -> None:
        self._providers = dict(providers)
        self._all_routes = dict(routes)
        self._routes = {}
        for name, route in routes.items():
            if route.provider in self._providers:
                self._routes[name] = route
            else:
                logger.warning(
                    "model unavailable: provider not configured",
                    extra={"model": name, "provider": route.provider},
                )

    def available_models(self) -> list[str]:
        return list(self._routes)

    def routes(self) -> dict[str, ModelRoute]:
        return dict(self._routes)

    def resolve(self, name: str) -> tuple[Provider, ModelRoute]:
        route = self._routes.get(name)
        if route is None:
            raise UnknownModelError(name, self.available_models())
        return self._providers[route.provider], route

    def candidates(self, name: str) -> list[tuple[Provider, ModelRoute]]:
        """The model's own route, then its fallbacks whose provider is configured."""
        _, primary = self.resolve(name)
        chain = [primary]
        for fallback in primary.fallbacks:
            route = self._all_routes[fallback]
            if route.provider in self._providers:
                chain.append(route)
        return [(self._providers[route.provider], route) for route in chain]

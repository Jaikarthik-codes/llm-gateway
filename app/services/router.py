"""Model routing: a gateway model name maps to a provider and that provider's model id.

Routes come from a YAML file (models.yaml) validated at startup.
"""

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import ConfigError
from app.providers.base import Provider

logger = logging.getLogger(__name__)

ProviderName = Literal["groq", "gemini"]


class ModelRoute(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: ProviderName
    model: str = Field(min_length=1)


class _ModelsFile(BaseModel):
    models: dict[str, ModelRoute] = Field(min_length=1)


def load_models_file(path: Path) -> dict[str, ModelRoute]:
    """Read and validate the model routing file, or raise ConfigError."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"Model config {path} not found (set MODELS_CONFIG_PATH).") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"Model config {path} is not valid YAML: {exc}") from None
    try:
        return _ModelsFile.model_validate(raw).models
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        raise ConfigError(f"Model config {path} is invalid: {problems}") from None


class UnknownModelError(Exception):
    def __init__(self, name: str, available: list[str]) -> None:
        super().__init__(name)
        self.name = name
        self.available = available


class ModelRouter:
    def __init__(self, routes: Mapping[str, ModelRoute], providers: Mapping[str, Provider]) -> None:
        self._providers = dict(providers)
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

"""Step 1.9: models.yaml maps gateway model names to a provider and its model id."""

from pathlib import Path

import pytest

from app.config import ConfigError
from app.providers.base import Provider
from app.schemas.chat import ChatCompletion, ChatCompletionRequest
from app.services.router import ModelRouter, UnknownModelError, load_models_file

FIXTURE = Path(__file__).parent / "fixtures" / "models.yaml"
REAL_CONFIG = Path(__file__).parent.parent / "models.yaml"


class FakeProvider(Provider):
    def __init__(self, name: str) -> None:
        self.name = name  # type: ignore[misc]

    async def chat(self, request: ChatCompletionRequest, model: str) -> ChatCompletion:
        raise NotImplementedError


def test_loads_routes_from_yaml() -> None:
    routes = load_models_file(FIXTURE)
    assert routes["fast"].provider == "groq"
    assert routes["fast"].model == "openai/gpt-oss-20b"
    assert routes["smart"].provider == "gemini"


def test_shipped_models_yaml_is_valid() -> None:
    routes = load_models_file(REAL_CONFIG)
    assert routes, "models.yaml must define at least one model"


def test_missing_file_is_a_clear_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_models_file(tmp_path / "nope.yaml")


@pytest.mark.parametrize(
    ("content", "fragment"),
    [
        ("models: [", "YAML"),
        ("models: {}", "at least 1"),
        ("models:\n  x:\n    provider: openai\n    model: gpt\n", "provider"),
        ("models:\n  x:\n    provider: groq\n", "model"),
        ("other: 1", "models"),
    ],
    ids=["bad-yaml", "empty", "unknown-provider", "missing-model", "no-models-key"],
)
def test_invalid_file_is_a_clear_config_error(tmp_path: Path, content: str, fragment: str) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(content)
    with pytest.raises(ConfigError) as excinfo:
        load_models_file(path)
    assert fragment in str(excinfo.value)
    assert str(path) in str(excinfo.value)


def test_resolve_returns_provider_and_route() -> None:
    groq, gemini = FakeProvider("groq"), FakeProvider("gemini")
    router = ModelRouter(load_models_file(FIXTURE), {"groq": groq, "gemini": gemini})
    provider, route = router.resolve("smart")
    assert provider is gemini
    assert route.model == "gemini-4-hydrogen"


def test_unknown_model_lists_available_models() -> None:
    router = ModelRouter(load_models_file(FIXTURE), {"groq": FakeProvider("groq")})
    with pytest.raises(UnknownModelError) as excinfo:
        router.resolve("gpt-5")
    assert excinfo.value.available == ["fast", "fast-ha"]


def test_models_without_a_configured_provider_are_unavailable() -> None:
    router = ModelRouter(load_models_file(FIXTURE), {"groq": FakeProvider("groq")})
    assert router.available_models() == ["fast", "fast-ha"]
    with pytest.raises(UnknownModelError):
        router.resolve("smart")


# --- Step 2.1: fallbacks ---


def test_fallbacks_are_loaded() -> None:
    routes = load_models_file(FIXTURE)
    assert routes["fast-ha"].fallbacks == ["smart"]
    assert routes["fast"].fallbacks == []


@pytest.mark.parametrize(
    ("content", "fragment"),
    [
        (
            "models:\n  a:\n    provider: groq\n    model: m\n    fallbacks: [ghost]\n",
            "unknown model 'ghost'",
        ),
        (
            "models:\n  a:\n    provider: groq\n    model: m\n    fallbacks: [a]\n",
            "cannot fall back to itself",
        ),
    ],
    ids=["unknown-fallback", "self-fallback"],
)
def test_bad_fallbacks_are_config_errors(tmp_path: Path, content: str, fragment: str) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(content)
    with pytest.raises(ConfigError, match=fragment):
        load_models_file(path)


def test_candidates_are_primary_then_fallbacks() -> None:
    groq, gemini = FakeProvider("groq"), FakeProvider("gemini")
    router = ModelRouter(load_models_file(FIXTURE), {"groq": groq, "gemini": gemini})
    candidates = router.candidates("fast-ha")
    assert [(p.name, r.model) for p, r in candidates] == [
        ("groq", "openai/gpt-oss-20b"),
        ("gemini", "gemini-4-hydrogen"),
    ]


def test_fallbacks_without_a_configured_provider_are_skipped() -> None:
    router = ModelRouter(load_models_file(FIXTURE), {"groq": FakeProvider("groq")})
    assert [p.name for p, _ in router.candidates("fast-ha")] == ["groq"]


def test_candidates_for_unknown_model_raise() -> None:
    router = ModelRouter(load_models_file(FIXTURE), {"groq": FakeProvider("groq")})
    with pytest.raises(UnknownModelError):
        router.candidates("nope")

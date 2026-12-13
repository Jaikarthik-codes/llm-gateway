"""Step 1.6: OpenAI-compatible request/response models for /v1/chat/completions."""

import pytest
from pydantic import ValidationError

from app.schemas.chat import ChatCompletion, ChatCompletionRequest

USER_MSG = {"role": "user", "content": "Hello"}


def _req(**overrides: object) -> ChatCompletionRequest:
    payload: dict[str, object] = {"model": "llama-3.3-70b", "messages": [USER_MSG]}
    payload.update(overrides)
    return ChatCompletionRequest.model_validate(payload)


def test_minimal_request_has_safe_defaults() -> None:
    request = _req()
    assert request.stream is False
    assert request.temperature is None
    assert request.messages[0].content == "Hello"


def test_text_content_parts_are_merged_into_a_string() -> None:
    parts = [{"type": "text", "text": "Line one"}, {"type": "text", "text": "Line two"}]
    request = _req(messages=[{"role": "user", "content": parts}])
    assert request.messages[0].content == "Line one\nLine two"


def test_non_text_content_parts_are_rejected_clearly() -> None:
    parts = [{"type": "image_url", "image_url": {"url": "http://x/y.png"}}]
    with pytest.raises(ValidationError, match="only text content parts are supported"):
        _req(messages=[{"role": "user", "content": parts}])


def test_unknown_fields_are_ignored_for_client_compatibility() -> None:
    request = _req(user="customer-42", seed=7)
    assert not hasattr(request, "user")


def test_max_completion_tokens_wins_over_max_tokens() -> None:
    assert _req(max_tokens=50).output_token_limit == 50
    assert _req(max_tokens=50, max_completion_tokens=80).output_token_limit == 80
    assert _req().output_token_limit is None


def test_stop_accepts_string_or_list() -> None:
    assert _req(stop="END").stop_sequences == ["END"]
    assert _req(stop=["a", "b"]).stop_sequences == ["a", "b"]
    assert _req().stop_sequences == []


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"messages": []}, "messages"),
        ({"model": ""}, "model"),
        ({"temperature": 2.5}, "temperature"),
        ({"temperature": -0.1}, "temperature"),
        ({"top_p": 1.5}, "top_p"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"n": 2}, "n"),
        ({"stop": ["a", "b", "c", "d", "e"]}, "stop"),
        ({"messages": [{"role": "robot", "content": "hi"}]}, "role"),
        ({"messages": [{"role": "system", "content": "be nice"}]}, "user message"),
        ({"messages": [{"role": "user", "content": "   "}]}, "empty"),
    ],
    ids=[
        "no-messages",
        "empty-model",
        "temp-high",
        "temp-low",
        "top-p",
        "max-tokens-0",
        "n-gt-1",
        "too-many-stops",
        "bad-role",
        "no-user-message",
        "blank-user-content",
    ],
)
def test_invalid_requests_are_rejected(overrides: dict[str, object], fragment: str) -> None:
    with pytest.raises(ValidationError) as excinfo:
        _req(**overrides)
    assert fragment in str(excinfo.value)


def test_completion_serializes_in_openai_shape() -> None:
    completion = ChatCompletion.create(
        model="llama-3.3-70b",
        content="Hi there!",
        finish_reason="stop",
        prompt_tokens=5,
        completion_tokens=3,
    )
    body = completion.model_dump()
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert isinstance(body["created"], int)
    assert body["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hi there!"},
            "finish_reason": "stop",
            "logprobs": None,
        }
    ]
    assert body["usage"] == {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}

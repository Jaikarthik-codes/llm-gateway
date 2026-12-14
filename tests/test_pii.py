"""Step 2.7: mask emails, phones (incl. +91), card numbers and Aadhaar-like numbers."""

import pytest

from app.schemas.chat import ChatCompletion, ChatCompletionRequest
from app.services.pii import (
    PiiMasker,
    StreamRestorer,
    luhn_valid,
    restore_completion,
    restore_text,
)

masker = PiiMasker()


def _mask(text: str) -> tuple[str, dict[str, str]]:
    return masker.mask_text(text)


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("mail me at ravi.kumar+work@example.co.in today", "EMAIL"),
        ("call +91 98765 43210 now", "PHONE"),
        ("call +91-9876543210 now", "PHONE"),
        ("call 09876543210 now", "PHONE"),
        ("call 9876543210 now", "PHONE"),
        ("call +1 415 555 2671 now", "PHONE"),
        ("card 4111 1111 1111 1111 exp 12/29", "CARD"),
        ("card 4111-1111-1111-1111 exp 12/29", "CARD"),
        ("card 5500005555555559 ok", "CARD"),
        ("aadhaar 2345 6789 0123 please", "AADHAAR"),
        ("aadhaar 234567890123 please", "AADHAAR"),
    ],
)
def test_each_kind_is_masked(text: str, kind: str) -> None:
    masked, mapping = _mask(text)
    assert f"[{kind}_1]" in masked
    [original] = mapping.values()
    assert original in text
    assert original not in masked


@pytest.mark.parametrize(
    "text",
    [
        "order 12345 shipped in 2026",
        "price is ₹1,50,000 or 150000",
        "card 4111 1111 1111 1112 fails Luhn",
        "id 1234 5678 9012 starts with 1",
        "version 1.2.3 and port 8080",
        "pin code 560001",
    ],
)
def test_non_pii_is_left_alone(text: str) -> None:
    masked, mapping = _mask(text)
    assert masked == text
    assert mapping == {}


def test_same_value_gets_same_placeholder_and_values_are_numbered() -> None:
    masked, mapping = _mask("a@x.com, b@y.org and again a@x.com")
    assert masked == "[EMAIL_1], [EMAIL_2] and again [EMAIL_1]"
    assert mapping == {"[EMAIL_1]": "a@x.com", "[EMAIL_2]": "b@y.org"}


def test_luhn() -> None:
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")


def test_mask_request_masks_every_message_and_keeps_the_original() -> None:
    request = ChatCompletionRequest.model_validate(
        {
            "model": "fast",
            "messages": [
                {"role": "system", "content": "Support agent for a@x.com"},
                {"role": "user", "content": "My phone is 9876543210, email a@x.com"},
            ],
        }
    )
    result = masker.mask_request(request)
    assert result.request.messages[0].content == "Support agent for [EMAIL_1]"
    assert result.request.messages[1].content == "My phone is [PHONE_1], email [EMAIL_1]"
    assert result.count == 2
    assert request.messages[1].content == "My phone is 9876543210, email a@x.com"


def test_restore_round_trip() -> None:
    original = "Write to a@x.com or call +91 98765 43210."
    masked, mapping = _mask(original)
    assert restore_text(masked, mapping) == original


def test_restore_ignores_unknown_placeholders() -> None:
    assert restore_text("hi [EMAIL_9]", {"[EMAIL_1]": "a@x.com"}) == "hi [EMAIL_9]"


def test_restore_completion_returns_a_copy() -> None:
    completion = ChatCompletion.create(
        model="fast",
        content="Sent to [EMAIL_1].",
        finish_reason="stop",
        prompt_tokens=1,
        completion_tokens=1,
    )
    restored = restore_completion(completion, {"[EMAIL_1]": "a@x.com"})
    assert restored.choices[0].message.content == "Sent to a@x.com."
    assert completion.choices[0].message.content == "Sent to [EMAIL_1]."


@pytest.mark.parametrize(
    "text",
    [
        "ref 9876 5432 1098 7654 3",  # 17 digits, fails Luhn
        "acct 2345 6789 0123 4567 8901 2345",  # 24 digits: too long for any detector
        "tracking 4111 1111 1111 1111 2222",  # a valid card number inside a longer run
    ],
)
def test_digit_runs_are_never_partly_masked(text: str) -> None:
    masked, mapping = _mask(text)
    assert masked == text
    assert mapping == {}


# --- Step 3.1: restoring placeholders split across stream chunks ---


def test_stream_restorer_handles_every_split_point() -> None:
    mapping = {"[EMAIL_1]": "a@x.com", "[PHONE_1]": "9876543210"}
    text = "Hi [EMAIL_1], call [PHONE_1]. Note [x] stays."
    expected = "Hi a@x.com, call 9876543210. Note [x] stays."
    for split in range(len(text) + 1):
        restorer = StreamRestorer(mapping)
        out = restorer.feed(text[:split]) + restorer.feed(text[split:]) + restorer.flush()
        assert out == expected, split


def test_stream_restorer_char_by_char() -> None:
    restorer = StreamRestorer({"[CARD_1]": "4111 1111 1111 1111"})
    out = "".join(restorer.feed(c) for c in "pay with [CARD_1] now") + restorer.flush()
    assert out == "pay with 4111 1111 1111 1111 now"


def test_stream_restorer_does_not_hold_text_forever() -> None:
    restorer = StreamRestorer({"[EMAIL_1]": "a@x.com"})
    long_bracket = "[" + "x" * 40
    assert restorer.feed(long_bracket) == long_bracket  # too long to be a placeholder

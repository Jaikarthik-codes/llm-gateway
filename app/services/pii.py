"""Mask personal data before a prompt leaves the gateway; optionally restore it after.

Each detected value becomes a placeholder like [EMAIL_1]; the same value gets the same
placeholder within one request so the model can still refer to it. The placeholder ->
value mapping lives only in memory for that request: it is never logged or stored.

Detectors run in this order, so longer numbers are claimed first:
  EMAIL, CARD (13-19 digits passing the Luhn check), PHONE (Indian +91/91/0 + 10 digits
  starting 6-9, or international +CC), AADHAAR (12 digits, first digit 2-9).
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from app.schemas.chat import ChatCompletion, ChatCompletionRequest

EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
# Number boundaries: no digit next to the match, even across one space or dash, so a
# 12-digit run inside a longer number (e.g. a card failing Luhn) is not half-masked.
_START = r"(?<![\d+])(?<!\d[ -])"
_END = r"(?![ -]?\d)"
CARD = re.compile(_START + r"(?:\d[ -]?){12,18}\d" + _END)
INDIAN_PHONE = re.compile(_START + r"(?:\+91[ -]?|91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}" + _END)
INTERNATIONAL_PHONE = re.compile(_START + r"\+\d{1,3}[ -]?(?:\d[ -]?){6,12}\d" + _END)
AADHAAR = re.compile(_START + r"[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}" + _END)

PLACEHOLDER = re.compile(r"\[(?:EMAIL|PHONE|CARD|AADHAAR)_\d+\]")
MAX_PLACEHOLDER_LENGTH = 24  # "[AADHAAR_123]" is 13; anything longer is not a placeholder


def luhn_valid(digits: str) -> bool:
    """Card-number checksum: cuts false positives such as long order numbers."""
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def _is_card(match: str) -> bool:
    digits = re.sub(r"\D", "", match)
    return 13 <= len(digits) <= 19 and luhn_valid(digits)


_DETECTORS: list[tuple[str, re.Pattern[str], Callable[[str], bool]]] = [
    ("EMAIL", EMAIL, lambda _: True),
    ("CARD", CARD, _is_card),
    ("PHONE", INDIAN_PHONE, lambda _: True),
    ("PHONE", INTERNATIONAL_PHONE, lambda _: True),
    ("AADHAAR", AADHAAR, lambda _: True),
]


@dataclass(frozen=True)
class MaskResult:
    request: ChatCompletionRequest
    mapping: dict[str, str]  # placeholder -> original value

    @property
    def count(self) -> int:
        return len(self.mapping)


class _Placeholders:
    """Hands out [KIND_n] placeholders, reusing one for a repeated value."""

    def __init__(self) -> None:
        self.mapping: dict[str, str] = {}
        self._by_value: dict[tuple[str, str], str] = {}
        self._counts: dict[str, int] = {}

    def get(self, kind: str, value: str) -> str:
        key = (kind, value)
        if key not in self._by_value:
            self._counts[kind] = self._counts.get(kind, 0) + 1
            placeholder = f"[{kind}_{self._counts[kind]}]"
            self._by_value[key] = placeholder
            self.mapping[placeholder] = value
        return self._by_value[key]


class PiiMasker:
    def _mask(self, text: str, placeholders: _Placeholders) -> str:
        for kind, pattern, is_valid in _DETECTORS:

            def replace(match: re.Match[str], kind: str = kind, is_valid=is_valid) -> str:
                value = match.group(0)
                return placeholders.get(kind, value) if is_valid(value) else value

            text = pattern.sub(replace, text)
        return text

    def mask_text(self, text: str) -> tuple[str, dict[str, str]]:
        placeholders = _Placeholders()
        return self._mask(text, placeholders), placeholders.mapping

    def mask_request(self, request: ChatCompletionRequest) -> MaskResult:
        placeholders = _Placeholders()
        messages = [
            m.model_copy(update={"content": self._mask(m.content, placeholders)})
            if m.content
            else m
            for m in request.messages
        ]
        masked = request.model_copy(update={"messages": messages})
        return MaskResult(request=masked, mapping=placeholders.mapping)


def restore_text(text: str, mapping: dict[str, str]) -> str:
    return PLACEHOLDER.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


def restore_completion(completion: ChatCompletion, mapping: dict[str, str]) -> ChatCompletion:
    """A copy of the completion with placeholders replaced by the original values."""
    if not mapping:
        return completion
    choices = [
        choice.model_copy(
            update={
                "message": choice.message.model_copy(
                    update={"content": restore_text(choice.message.content, mapping)}
                )
            }
        )
        if choice.message.content
        else choice
        for choice in completion.choices
    ]
    return completion.model_copy(update={"choices": choices})


class StreamRestorer:
    """Restores placeholders in streamed text, where one may be split across chunks.

    Text after an unclosed "[" is held back (at most MAX_PLACEHOLDER_LENGTH characters)
    until we know whether it is a placeholder.
    """

    def __init__(self, mapping: dict[str, str]) -> None:
        self._mapping = mapping
        self._pending = ""

    def feed(self, text: str) -> str:
        if not self._mapping:
            return text
        self._pending += text
        start = self._pending.rfind("[")
        held = (
            start != -1
            and "]" not in self._pending[start:]
            and len(self._pending) - start < MAX_PLACEHOLDER_LENGTH
        )
        ready, self._pending = (
            (self._pending[:start], self._pending[start:]) if held else (self._pending, "")
        )
        return restore_text(ready, self._mapping)

    def flush(self) -> str:
        ready, self._pending = self._pending, ""
        return restore_text(ready, self._mapping)

"""A simple per-provider circuit breaker (in memory, per process).

closed    -> calls flow; consecutive failures are counted
open      -> after `failure_threshold` failures: the provider is skipped for `cooldown_seconds`
half_open -> after the cooldown: one trial call; success closes, failure re-opens

Trade-off: state lives in this process. With several gateway instances each has its own
breaker; a Redis-backed breaker would share state at the cost of a round trip per call.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from app.providers.base import ProviderError

State = Literal["closed", "open", "half_open"]


class CircuitOpenError(ProviderError):
    """Every candidate provider is cooling down; nothing was called."""

    retryable = True


@dataclass
class _Circuit:
    failures: int = 0
    opened_at: float | None = None
    trial_started_at: float | None = None


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 5,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._circuits: dict[str, _Circuit] = {}

    def _get(self, name: str) -> _Circuit:
        return self._circuits.setdefault(name, _Circuit())

    def state(self, name: str) -> State:
        circuit = self._get(name)
        if circuit.opened_at is None:
            return "closed"
        if self._clock() - circuit.opened_at >= self.cooldown_seconds:
            return "half_open"
        return "open"

    def failures(self, name: str) -> int:
        return self._get(name).failures

    def allow(self, name: str) -> bool:
        """May we call this provider now? In half_open, only one trial at a time."""
        state = self.state(name)
        if state == "closed":
            return True
        if state == "open":
            return False
        circuit = self._get(name)
        now = self._clock()
        trial_running = (
            circuit.trial_started_at is not None
            and now - circuit.trial_started_at < self.cooldown_seconds
        )
        if trial_running:
            return False
        circuit.trial_started_at = now
        return True

    def record_success(self, name: str) -> None:
        self._circuits[name] = _Circuit()

    def record_failure(self, name: str) -> None:
        circuit = self._get(name)
        circuit.failures += 1
        circuit.trial_started_at = None
        if circuit.opened_at is not None or circuit.failures >= self.failure_threshold:
            circuit.opened_at = self._clock()  # open, or re-open after a failed trial

    def retry_after(self, name: str) -> float:
        """Seconds until the provider may be tried again (0 if it may be tried now)."""
        circuit = self._get(name)
        if circuit.opened_at is None:
            return 0.0
        return max(0.0, self.cooldown_seconds - (self._clock() - circuit.opened_at))

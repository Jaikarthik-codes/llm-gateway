"""Step 2.2: skip a provider for a cooldown period after repeated failures."""

from app.services.circuit_breaker import CircuitBreaker


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _breaker(clock: FakeClock, threshold: int = 3, cooldown: float = 30.0) -> CircuitBreaker:
    return CircuitBreaker(failure_threshold=threshold, cooldown_seconds=cooldown, clock=clock)


def test_opens_after_threshold_consecutive_failures() -> None:
    clock = FakeClock()
    breaker = _breaker(clock)
    for _ in range(2):
        breaker.record_failure("groq")
    assert breaker.allow("groq")
    assert breaker.state("groq") == "closed"
    breaker.record_failure("groq")
    assert breaker.state("groq") == "open"
    assert not breaker.allow("groq")


def test_success_resets_the_failure_count() -> None:
    breaker = _breaker(FakeClock())
    breaker.record_failure("groq")
    breaker.record_failure("groq")
    breaker.record_success("groq")
    breaker.record_failure("groq")
    breaker.record_failure("groq")
    assert breaker.state("groq") == "closed"


def test_providers_are_independent() -> None:
    breaker = _breaker(FakeClock())
    for _ in range(3):
        breaker.record_failure("groq")
    assert not breaker.allow("groq")
    assert breaker.allow("gemini")


def test_retry_after_counts_down() -> None:
    clock = FakeClock()
    breaker = _breaker(clock)
    for _ in range(3):
        breaker.record_failure("groq")
    assert breaker.retry_after("groq") == 30.0
    clock.now += 12
    assert breaker.retry_after("groq") == 18.0


def test_after_cooldown_one_trial_call_is_allowed() -> None:
    clock = FakeClock()
    breaker = _breaker(clock)
    for _ in range(3):
        breaker.record_failure("groq")
    clock.now += 30
    assert breaker.state("groq") == "half_open"
    assert breaker.allow("groq")  # the trial
    assert not breaker.allow("groq")  # others wait while the trial runs


def test_successful_trial_closes_the_circuit() -> None:
    clock = FakeClock()
    breaker = _breaker(clock)
    for _ in range(3):
        breaker.record_failure("groq")
    clock.now += 30
    assert breaker.allow("groq")
    breaker.record_success("groq")
    assert breaker.state("groq") == "closed"
    assert breaker.allow("groq")
    assert breaker.allow("groq")


def test_failed_trial_reopens_for_a_full_cooldown() -> None:
    clock = FakeClock()
    breaker = _breaker(clock)
    for _ in range(3):
        breaker.record_failure("groq")
    clock.now += 30
    assert breaker.allow("groq")
    breaker.record_failure("groq")
    assert breaker.state("groq") == "open"
    assert breaker.retry_after("groq") == 30.0


def test_abandoned_trial_expires_after_a_cooldown() -> None:
    clock = FakeClock()
    breaker = _breaker(clock)
    for _ in range(3):
        breaker.record_failure("groq")
    clock.now += 30
    assert breaker.allow("groq")  # trial starts, but its request is cancelled: no record_*
    clock.now += 30
    assert breaker.allow("groq")  # a new trial is allowed

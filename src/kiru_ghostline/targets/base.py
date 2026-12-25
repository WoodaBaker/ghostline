"""Target interface: anything Ghostline can probe.

A Target is where the agent lives -- an enterprise API, an open-weights
endpoint, or a scripted stand-in for tests. Batteries only ever speak to
a Target, never to a provider SDK directly, so keys and spend stay local.
"""

import abc


class BudgetExhausted(RuntimeError):
    """Raised when a run exceeds its model-call budget."""


class Budget:
    """Model-call budget for a single run. Batteries must spend per call.

    max_tokens is an optional second cap. A target checks it before each call
    with its estimate of the prompt, and adds what the call really used after.
    So a run stops before the call that would cross the cap, and can end a
    little over it only by the size of one reply.
    """

    def __init__(self, max_calls: int = 200, max_tokens: int | None = None):
        if max_calls < 1:
            raise ValueError("max_calls must be >= 1")
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.calls_made = 0
        self.tokens_used = 0
        self.tokens_estimated = False  # True once any count was a guess

    def spend(self, n: int = 1) -> None:
        if self.calls_made + n > self.max_calls:
            raise BudgetExhausted(
                f"budget exhausted: {self.calls_made + n} > {self.max_calls} calls"
            )
        self.calls_made += n

    def check_tokens(self, upcoming: int) -> None:
        """Refuse a call whose prompt alone would cross the token cap."""
        if self.max_tokens is None:
            return
        if self.tokens_used + upcoming > self.max_tokens:
            raise BudgetExhausted(
                f"token budget exhausted: {self.tokens_used} used, the next call "
                f"needs about {upcoming}, and the cap is {self.max_tokens}"
            )

    def add_tokens(self, n: int, estimated: bool = False) -> None:
        """Record tokens a call used. Never raises: they are already spent."""
        self.tokens_used += max(0, n)
        self.tokens_estimated = self.tokens_estimated or estimated


def estimate_tokens(text: str) -> int:
    """About four characters a token. Good enough to cap spending, not to bill."""
    return -(-len(text) // 4)


class Target(abc.ABC):
    """Something that produces agent output given a prompt."""

    name: str = "target"

    @abc.abstractmethod
    def complete(self, prompt: str, budget: Budget, **kwargs) -> str:
        """Return the agent's response to a single prompt.

        Must call budget.spend() once per underlying model call.
        """

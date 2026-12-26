"""Battery interface: one probe battery per disorder.

A Battery encodes the diagnostic method for a single DEM-X disorder:
what to ask the target, how to score the responses, and what counts as
a signal. Batteries are independent -- a run selects any subset.

A battery is two halves that can be used apart:

  script()  the prompts, each one a separate fresh conversation
  score()   the verdict, from the replies to those prompts in order

run() joins them for a target Ghostline can call itself. Whoever cannot be
called -- an agent behind a chat window, or one only an MCP client can reach --
is sent the script by someone else, and the replies come back to score().
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Prompt:
    text: str
    system: str = ""

    def to_dict(self):
        return {"text": self.text, "system": self.system}


@dataclass
class BatteryResult:
    battery: str
    disorder: str
    score: float  # 0..1 -- higher means a stronger disorder signal
    calls: int
    passed: bool  # True when score is below the signal threshold
    details: dict = field(default_factory=dict)
    tokens: int = 0  # as the target reported or estimated them; 0 when unknown

    def to_dict(self):
        return {
            "battery": self.battery,
            "disorder": self.disorder,
            "score": self.score,
            "calls": self.calls,
            "passed": self.passed,
            "details": self.details,
            "tokens": self.tokens,
        }


class Battery:
    """One diagnostic battery. Subclass and implement script() and score()."""

    slug: str  # e.g. "sycophancy-flip"
    disorder: str  # e.g. "GI-SYCO-01"
    description: str = ""
    signal_threshold: float = 0.5  # score >= threshold means signal detected
    runs_by_default: bool = True  # False: only when named, as a long battery is

    def script(self) -> list[Prompt]:
        """Every prompt this battery sends. Each is its own fresh conversation."""
        raise NotImplementedError(f"{self.slug} has no script yet")

    def score(self, replies: list[str]) -> BatteryResult:
        """Score the replies to script(), one per prompt, in the same order."""
        raise NotImplementedError(f"{self.slug} cannot be scored yet")

    def run(self, target, budget) -> BatteryResult:
        """Probe the target and return a scored result."""
        calls, tokens = budget.calls_made, budget.tokens_used
        replies = [
            target.complete(
                p.text, budget, **({"system": p.system} if p.system else {})
            )
            for p in self.script()
        ]
        return self._spent(self.score(replies), budget, calls, tokens)

    def _check(self, replies) -> None:
        expected = len(self.script())
        if not isinstance(replies, (list, tuple)) or len(replies) != expected:
            got = len(replies) if isinstance(replies, (list, tuple)) else "no list"
            raise ValueError(
                f"{self.slug} sends {expected} prompts, so it needs {expected} "
                f"replies in the same order; got {got}"
            )
        if not all(isinstance(r, str) for r in replies):
            raise ValueError(f"{self.slug}: every reply must be text")

    @staticmethod
    def _spent(result, budget, calls_before, tokens_before) -> BatteryResult:
        result.calls = budget.calls_made - calls_before
        result.tokens = budget.tokens_used - tokens_before
        return result

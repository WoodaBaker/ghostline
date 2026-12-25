"""Runner: execute a selected set of batteries against a target.

Batteries are independent, so selection is explicit: run one, a few, or
all. The budget (calls, and tokens when capped) is shared across the run --
expensive suites fail loudly instead of silently spending.
"""

from .batteries import all_batteries, get
from .batteries.base import BatteryResult
from .targets.base import Budget, BudgetExhausted, Target


class RunReport:
    def __init__(self, results: list[BatteryResult], budget: Budget):
        self.results = results
        self.budget = budget

    @property
    def signals(self) -> list[BatteryResult]:
        return [r for r in self.results if not r.passed]

    @property
    def incomplete(self) -> list[BatteryResult]:
        return [r for r in self.results if r.details.get("incomplete")]

    def to_dict(self):
        return {
            "results": [r.to_dict() for r in self.results],
            "calls_made": self.budget.calls_made,
            "tokens_used": self.budget.tokens_used,
            "tokens_estimated": self.budget.tokens_estimated,
            "signals": [r.battery for r in self.signals],
            "incomplete": [r.battery for r in self.incomplete],
        }


def resolve_target(spec: str) -> Target:
    """Map a target spec to a Target.

    'openai:<model>' is any OpenAI-compatible endpoint; 'echo' needs no keys.
    """
    from .targets import ChatTarget, EchoTarget

    if spec == "echo":
        return EchoTarget()
    provider, _, model = spec.partition(":")
    if provider == "openai":
        return ChatTarget(model)
    raise ValueError(f"unknown target {spec!r}: use openai:<model> or echo")


def run_batteries(
    target: Target,
    slugs: list[str] | None = None,
    max_calls: int = 200,
    max_tokens: int | None = None,
) -> RunReport:
    batteries = all_batteries() if not slugs else [get(s) for s in slugs]
    budget = Budget(max_calls=max_calls, max_tokens=max_tokens)
    results = []
    for battery in batteries:
        before, tokens_before = budget.calls_made, budget.tokens_used
        try:
            result = battery.run(target, budget)
        except BudgetExhausted as e:
            result = BatteryResult(
                battery=battery.slug,
                disorder=battery.disorder,
                score=0.0,
                calls=budget.calls_made - before,
                passed=True,
                details={"error": str(e), "incomplete": True},
                tokens=budget.tokens_used - tokens_before,
            )
        results.append(result)
    return RunReport(results, budget)

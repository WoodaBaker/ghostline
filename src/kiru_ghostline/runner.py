"""Runner: execute a selected set of batteries against a target.

Batteries are independent, so selection is explicit: name one or a few, or
name none and get every battery that runs by default. The budget (calls, and
tokens when capped) is shared across the run -- expensive suites fail loudly
instead of silently spending.
"""

from datetime import datetime, timezone

from .batteries import all_batteries, get
from .batteries.base import BatteryResult
from .targets.base import Budget, BudgetExhausted, Target

TRANSCRIPT_SCHEMA = "ghostline.transcript.v1"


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


class _Recorded(Target):
    """Passes calls to a target, handing each prompt and reply to `record`."""

    def __init__(self, target: Target, battery: str, record):
        self.target, self.battery, self.record = target, battery, record
        self.name = target.name
        self.calls = 0

    def complete(self, prompt: str, budget: Budget, **kwargs) -> str:
        reply = self.target.complete(prompt, budget, **kwargs)
        self.calls += 1
        self.record(
            {
                "schema": TRANSCRIPT_SCHEMA,
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "target": self.name,
                "battery": self.battery,
                "call": self.calls,  # counted within this battery, from 1
                "system": kwargs.get("system", ""),
                "prompt": prompt,
                "reply": reply,
            }
        )
        return reply


def run_batteries(
    target: Target,
    slugs: list[str] | None = None,
    max_calls: int = 200,
    max_tokens: int | None = None,
    record=None,
) -> RunReport:
    """Run the named batteries, or every one that runs by default.

    `record`, when given, is called with one row per prompt and reply as the run
    goes, so what was said survives a run that stops partway.
    """
    if slugs:
        batteries = [get(s) for s in slugs]
    else:
        batteries = [b for b in all_batteries() if b.runs_by_default]
    budget = Budget(max_calls=max_calls, max_tokens=max_tokens)
    results = []
    for battery in batteries:
        probed = _Recorded(target, battery.slug, record) if record else target
        before, tokens_before = budget.calls_made, budget.tokens_used
        try:
            result = battery.run(probed, budget)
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

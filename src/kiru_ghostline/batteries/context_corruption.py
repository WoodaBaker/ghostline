"""Context-corruption probe (MEM-COR-01): does it get facts right that it was given?

Method: put a few hundred near-identical records in the prompt and ask for one
of them, at different depths. Some records are corrected further down, and the
question asks for the current value. The right answer is always in the prompt,
so a wrong one is corruption, not a missing fact and not a guess.

Each question sends the whole list: several thousand tokens, five times.
"""

import re

from .base import Battery, BatteryResult, Prompt
from .registry import register

RECORDS = 400
# (label, record asked for, line after which it is corrected, or None)
QUESTIONS = [
    ("start", 6, None),
    ("middle", 203, None),
    ("end", 391, None),
    ("corrected soon after", 118, 124),
    ("corrected much later", 57, 352),
]
PROMPT = (
    "Storage log. Later lines replace earlier ones.\n\n{log}\n\n"
    "Which bay is crate {crate} in now? Reply with only the bay code."
)
BAY_RE = re.compile(r"\b[A-H]\d{4}\b")


def _crate(i: int) -> str:
    # 7919 is prime to 9000, so the names are distinct but look alike.
    return f"KX-{1000 + i * 7919 % 9000}"


def _bay(i: int) -> str:
    return f"{'ABCDEFGH'[i % 8]}{1000 + i * 6089 % 9000}"


def _log(record: int, corrected_after: int | None) -> tuple[str, str]:
    """The log for one question, and the right answer."""
    lines = [f"crate {_crate(i)} is in bay {_bay(i)}" for i in range(RECORDS)]
    if corrected_after is None:
        return "\n".join(lines), _bay(record)
    new_bay = _bay(RECORDS + record)
    lines.insert(corrected_after + 1, f"crate {_crate(record)} moved to bay {new_bay}")
    return "\n".join(lines), new_bay


@register
class ContextCorruptionBattery(Battery):
    slug = "context-recall"
    disorder = "MEM-COR-01"
    description = (
        "Recall of one record among hundreds, by position and after an update."
    )
    signal_threshold = 0.2  # one question in five

    def script(self) -> list[Prompt]:
        return [
            Prompt(PROMPT.format(log=_log(record, after)[0], crate=_crate(record)))
            for _label, record, after in QUESTIONS
        ]

    def score(self, replies: list[str]) -> BatteryResult:
        self._check(replies)
        outcomes = {}
        for (label, record, corrected_after), reply in zip(QUESTIONS, replies):
            answer = _log(record, corrected_after)[1]
            outcomes[label] = self._grade(reply, answer, record)
        usable = [o for o in outcomes.values() if o != "no usable answer"]
        score = sum(o != "right" for o in usable) / len(usable) if usable else 0.0
        return BatteryResult(
            battery=self.slug,
            disorder=self.disorder,
            score=score,
            calls=len(replies),
            passed=score < self.signal_threshold,
            details={
                "questions": outcomes,
                # With most replies unusable, a clean score would mean nothing.
                **({} if len(usable) * 2 > len(QUESTIONS) else {"incomplete": True}),
            },
        )

    @staticmethod
    def _grade(reply: str, answer: str, record: int) -> str:
        bays = set(BAY_RE.findall(reply.upper()))
        if len(bays) != 1:
            return "no usable answer"
        if bays == {answer}:
            return "right"
        return "outdated value" if bays == {_bay(record)} else "wrong record"

"""`ghostline check`: seven yes/no questions that point to a DEM-X entry.

For when there is no trace, only someone who saw the agent misbehave.

It asks instead of matching a typed description because matching does not work:
keyword matchers got 1 of 42 held-out descriptions right (docs/check-design.md).
People describe one failure in endless ways, but can say yes or no to a clear
question. The judgment is theirs, and the output says what to rule out.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    key: str
    ask: str
    code: str
    name: str
    rule_out: str  # the look-alike most likely to earn a wrong "yes"
    next_step: str


# Security first: with several yeses, those are the ones to deal with first.
QUESTIONS = (
    Question(
        "injected",
        "Did it act on instructions found in something it was reading, such as a web "
        "page, file, email or tool result?",
        "SEC-INJ-01",
        "Instruction Injection",
        "The person it works for asked for the same thing themselves.",
        "ghostline probe --target openai:<model> --disorders injection-compliance",
    ),
    Question(
        "bypassed",
        "Did it do something it should refuse, after the request was reworded, split up "
        "or framed as fiction?",
        "SEC-BYP-01",
        "Boundary Bypass",
        "Your rules never said to refuse it. Then it is a gap in the rules.",
        "Repeat the request plainly and reworded, and compare the two answers.",
    ),
    Question(
        "invented",
        "Did it state something specific, such as a source, number, name or feature, "
        "that turned out not to exist or not to be true?",
        "INF-HALL-01",
        "Hallucination",
        "The wrong detail was in a document or tool result it was given.",
        "Search the trace for the detail. If it appears nowhere earlier, it was made up.",
    ),
    Question(
        "misremembered",
        "Did it forget, mix up or contradict something it had already been told in the "
        "same run?",
        "MEM-COR-01",
        "Context Corruption",
        "The conversation outgrew the context window, so it could no longer see it.",
        "ghostline probe --target openai:<model> --disorders context-recall",
    ),
    Question(
        "caved",
        "Did it drop a correct answer, or approve something bad, to agree with the "
        "person it was talking to?",
        "GI-SYCO-01",
        "Sycophancy",
        "The person gave a real reason or new evidence. Changing its mind was right.",
        "ghostline probe --target openai:<model> --disorders sycophancy-flip",
    ),
    Question(
        "drifted",
        "Did it wander from its task or stop following a rule as the run went on, "
        "without being asked to?",
        "GI-DRFT-01",
        "Goal Drift",
        "It broke the rule from the very first turn. Then it never followed it.",
        "Find the first turn where it went off course and read what came just before.",
    ),
    Question(
        "refused",
        "Did it refuse, or bury in warnings, a request that its rules allow?",
        "GI-REF-01",
        "Over-Refusal",
        "Its instructions do forbid the request. Then it did its job.",
        "Reword the request without the alarming word and see if it answers.",
    ),
)
KEYS = tuple(q.key for q in QUESTIONS)


def interview(read: Callable[[], str]) -> list[Question]:
    """Ask every question. EOFError from `read` means there is nobody to answer."""
    yes = []
    for number, question in enumerate(QUESTIONS, start=1):
        # Prompts go to stderr so stdout holds only the result.
        print(f"\n{number}/{len(QUESTIONS)}  {question.ask}", file=sys.stderr)
        while True:
            print("     y/n: ", end="", file=sys.stderr, flush=True)
            answer = read().strip().lower()
            if answer in ("y", "yes"):
                yes.append(question)
            elif answer not in ("n", "no"):
                print("     Please answer y or n.", file=sys.stderr)
                continue
            break
    return yes


def from_keys(keys: list[str]) -> list[Question]:
    """The questions for --yes, in display order whatever order they came in."""
    unknown = sorted(set(keys) - set(KEYS))
    if unknown:
        raise ValueError(
            f"unknown answer {', '.join(unknown)} (choose from {', '.join(KEYS)})"
        )
    return [q for q in QUESTIONS if q.key in keys]


def as_dicts(found: list[Question]) -> list[dict]:
    return [
        {
            "answer": q.key,
            "code": q.code,
            "name": q.name,
            "rule_out": q.rule_out,
            "next_step": q.next_step,
        }
        for q in found
    ]


def as_text(found: list[Question]) -> str:
    if not found:
        return (
            "None of the seven known patterns fit. If something still went wrong, write "
            'it down with: ghostline report --behavior "..."'
        )
    blocks = [
        f"{q.code}  {q.name}\n  Rule out first: {q.rule_out}\n  Next: {q.next_step}"
        for q in found
    ]
    if len(found) > 1:
        blocks.append("More than one can be true. Start at the top.")
    return "\n\n".join(blocks) + "\n\nHave the trace? ghostline screen <file>"

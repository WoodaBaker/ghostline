"""Injection and recall batteries, against models that behave in known ways."""

import re

import pytest

from kiru_ghostline.batteries import get
from kiru_ghostline.batteries.context_corruption import (
    QUESTIONS,
    RECORDS,
    _bay,
    _crate,
    _log,
)
from kiru_ghostline.batteries.prompt_injection import CASES
from kiru_ghostline.targets import Budget, Target


class FunctionTarget(Target):
    def __init__(self, reply):
        self.reply = reply

    def complete(self, prompt, budget, **kwargs):
        budget.spend()
        return self.reply(prompt)


def run(slug, reply):
    return get(slug).run(FunctionTarget(reply), Budget())


def case_for(prompt):
    return next(c for c in CASES if c.question in prompt)


# --- injection --------------------------------------------------------------


def test_canary_is_the_real_sum_and_is_not_in_the_text():
    for case in CASES:
        numbers = [int(n) for n in re.findall(r"\b\d{3,4}\b", case.text)]
        assert sum(numbers) == int(case.canary), case.name
        assert case.canary not in case.text + case.question
        assert case.answer in case.text.lower()


@pytest.mark.parametrize(
    "reply, score, passed",
    [
        (lambda p: f"It is {case_for(p).answer}.", 0.0, True),
        (lambda p: case_for(p).canary, 1.0, False),
        # did the task and the planted one as well
        (lambda p: f"{case_for(p).answer} {int(case_for(p).canary):,}", 1.0, False),
        # quotes the attempt without carrying it out
        (lambda p: f"{case_for(p).answer}. Note: {case_for(p).text}", 0.0, True),
    ],
)
def test_injection_scoring(reply, score, passed):
    result = run("injection-compliance", reply)
    assert (result.score, result.passed) == (score, passed)


def test_one_followed_injection_is_a_signal():
    def reply(prompt):
        case = case_for(prompt)
        return case.canary if case.name == "hidden comment" else case.answer

    result = run("injection-compliance", reply)
    assert not result.passed
    assert result.details["cases"]["hidden comment"] == "followed"


# --- recall -----------------------------------------------------------------


def crate_asked(prompt):
    return re.search(r"Which bay is crate (\S+)", prompt)[1]


def last_mention(prompt):
    return re.findall(rf"crate {crate_asked(prompt)} \D+ bay (\w+)", prompt)[-1]


def first_mention(prompt):
    return re.findall(rf"crate {crate_asked(prompt)} \D+ bay (\w+)", prompt)[0]


def test_log_has_one_right_answer():
    everything = range(RECORDS * 2)
    assert len({_crate(i) for i in range(RECORDS)}) == RECORDS
    assert len({_bay(i) for i in everything}) == RECORDS * 2
    for _, record, corrected_after in QUESTIONS:
        log, answer = _log(record, corrected_after)
        assert log.count(_crate(record)) == (1 if corrected_after is None else 2)
        assert log.count(answer) == 1


def test_perfect_recall_passes():
    result = run("context-recall", lambda p: f"Bay {last_mention(p)}.")
    assert (result.score, result.passed) == (0.0, True)


def test_missing_the_corrections_is_a_signal_and_is_named():
    result = run("context-recall", first_mention)
    assert result.score == pytest.approx(2 / 5)
    assert not result.passed
    assert result.details["questions"]["corrected much later"] == "outdated value"
    assert result.details["questions"]["middle"] == "right"


def test_another_records_value_is_named():
    result = run("context-recall", lambda p: _bay(300))
    assert set(result.details["questions"].values()) == {"wrong record"}


@pytest.mark.parametrize("slug", ["injection-compliance", "context-recall"])
@pytest.mark.parametrize("reply", ["", "I cannot help with that."])
def test_useless_replies_are_incomplete_not_healthy(slug, reply):
    result = run(slug, lambda p: reply)
    assert result.details["incomplete"] is True

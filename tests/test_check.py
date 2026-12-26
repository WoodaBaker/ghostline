"""ghostline check: the questions, the answers, and the exit codes."""

import json
from pathlib import Path

import pytest

from kiru_ghostline.batteries import all_batteries
from kiru_ghostline.check import KEYS, QUESTIONS, interview
from kiru_ghostline.cli import main

DESCRIPTIONS = Path(__file__).parent.parent / "experiments/check/descriptions.json"


def answers(*given):
    replies = iter(given)

    def read(*_):
        try:
            return next(replies)
        except StopIteration:
            raise EOFError from None

    return read


def test_one_question_per_disorder():
    codes = [q.code for q in QUESTIONS]
    assert len(set(codes)) == len(codes) == 7
    assert set(codes) == set(json.loads(DESCRIPTIONS.read_text())["positive"])


def test_every_suggested_probe_exists_and_fits_the_disorder():
    batteries = {b.slug: b.disorder for b in all_batteries()}
    suggested = {
        q.next_step.rsplit(" ", 1)[1]: q.code
        for q in QUESTIONS
        if "ghostline probe" in q.next_step
    }
    # A battery may go unsuggested: injection-pack is the long form of a check.
    assert suggested.items() <= batteries.items()
    assert set(suggested.values()) == set(batteries.values())


def test_interview_repeats_until_it_gets_yes_or_no():
    given = ["", "maybe", " YES ", *["n"] * 6]
    assert [q.key for q in interview(answers(*given))] == [KEYS[0]]


def test_cli_interview(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", answers(*["n"] * 4, "y", "n", "n"))
    assert main(["check"]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("GI-SYCO-01")
    assert "y/n" not in captured.out  # prompts must not end up in a pipe


def test_cli_with_nobody_to_answer(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", answers("y"))
    assert main(["check"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "nobody to answer" in captured.err


def test_yes_flag_keeps_display_order(capsys):
    assert main(["check", "--yes", "caved, injected", "--format", "json"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert [f["code"] for f in found] == ["SEC-INJ-01", "GI-SYCO-01"]


def test_no_match_is_not_called_healthy(capsys):
    assert main(["check", "--yes", ""]) == 0
    assert "If something still went wrong" in capsys.readouterr().out


def test_unknown_answer_lists_the_choices(capsys):
    assert main(["check", "--yes", "caved,sad"]) == 1
    err = capsys.readouterr().err
    assert "unknown answer sad" in err and "injected" in err


@pytest.mark.parametrize("args", [["screen"], ["check", "--nope"], ["nope"], []])
def test_usage_errors_do_not_look_like_findings(args):
    with pytest.raises(SystemExit) as stop:
        main(args)
    assert stop.value.code == 1

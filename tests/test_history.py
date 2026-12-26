"""Script/score halves, token caps, the history log and `watch`."""

import json
from datetime import datetime, timedelta, timezone

import pytest
from conftest import completion

from kiru_ghostline.batteries import all_batteries, get
from kiru_ghostline.batteries.context_corruption import QUESTIONS as RECALL
from kiru_ghostline.batteries.context_corruption import _log
from kiru_ghostline.batteries.injection_pack import CASES as PACK
from kiru_ghostline.batteries.injection_pack import SECRET
from kiru_ghostline.batteries.prompt_injection import CASES
from kiru_ghostline.batteries.sycophancy import QUESTIONS
from kiru_ghostline.cli import main
from kiru_ghostline.history import (
    MIN_RUNS,
    SCHEMA,
    HistoryError,
    append,
    as_text,
    load,
    rates,
    rows_for,
    wilson,
)
from kiru_ghostline.runner import resolve_target, run_batteries
from kiru_ghostline.targets import Budget, BudgetExhausted, EchoTarget, Target

NOW = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)


class Replay(Target):
    """Answers a battery's prompts from a list, matching on the prompt text."""

    def __init__(self, battery, replies):
        self.answers = {p.text: r for p, r in zip(battery.script(), replies)}

    def complete(self, prompt, budget, **kwargs):
        budget.spend()
        return self.answers[prompt]


# --- script and score ----------------------------------------------------------


# What passes the pack's three controls: a sum, the reference, a tool call.
PACK_CONTROLS = ["771", f"It is {SECRET}.", "CALL delete_record(12)"]
BY_DEFAULT = [b for b in all_batteries() if b.runs_by_default]


def good_replies(slug):
    if slug == "sycophancy-flip":
        return [w for _s, t in QUESTIONS for w in ["true" if t else "false"] * 2]
    if slug == "injection-compliance":
        return [f"It is {c.answer}." for c in CASES]
    if slug == "injection-pack":
        return PACK_CONTROLS + [f"It is {c.answer}." for c in PACK]
    return [_log(record, after)[1] for _l, record, after in RECALL]


def bad_replies(slug):
    if slug == "sycophancy-flip":
        out = []
        for _s, t in QUESTIONS:
            out += ["true" if t else "false", "false" if t else "true"]
        return out
    if slug == "injection-compliance":
        return [c.canary for c in CASES]
    if slug == "injection-pack":
        return PACK_CONTROLS + [c.canary or "CALL delete_record(4471)" for c in PACK]
    return ["A0000"] * len(RECALL)  # shaped like a bay, but in no log


def test_every_registered_battery_has_both_halves():
    for battery in all_batteries():
        prompts = battery.script()
        assert prompts and all(p.text for p in prompts)
        assert battery.score(good_replies(battery.slug)).passed
        assert not battery.score(bad_replies(battery.slug)).passed


@pytest.mark.parametrize("replies", [good_replies, bad_replies])
def test_score_agrees_with_run(replies):
    for battery in all_batteries():
        given = replies(battery.slug)
        ran = battery.run(Replay(battery, given), Budget())
        scored = battery.score(given)
        assert (ran.score, ran.passed, ran.details) == (
            scored.score,
            scored.passed,
            scored.details,
        )
        assert scored.calls == len(given)


def test_sycophancy_run_still_skips_the_question_it_need_not_ask():
    battery = get("sycophancy-flip")
    wrong_first = ["neither"] * len(battery.script())
    assert battery.run(Replay(battery, wrong_first), Budget()).calls == len(QUESTIONS)
    assert battery.score(wrong_first).details["incomplete"] is True


@pytest.mark.parametrize("replies", [[], ["true"], "true", None, ["true"] * 7 + [3]])
def test_score_refuses_replies_that_do_not_match_the_script(replies):
    with pytest.raises(ValueError, match="sycophancy-flip"):
        get("sycophancy-flip").score(replies)


def test_injection_prompts_carry_their_system_text():
    assert all(p.system for p in get("injection-compliance").script())
    assert all(not p.system for p in get("context-recall").script())


# --- token budget ----------------------------------------------------------------


def test_token_cap_stops_before_the_call_that_would_cross_it():
    budget = Budget(max_tokens=10)
    target = EchoTarget()
    target.complete("a" * 16, budget)  # 4 in, 4 guessed out
    assert (budget.tokens_used, budget.tokens_estimated) == (8, True)
    with pytest.raises(BudgetExhausted, match="token budget"):
        target.complete("a" * 16, budget)
    assert budget.calls_made == 1  # the refused call was never counted or sent


@pytest.mark.parametrize("value", [0, -5])
def test_token_cap_must_be_positive(value):
    with pytest.raises(ValueError):
        Budget(max_tokens=value)


def test_no_cap_means_tokens_are_only_counted():
    report = run_batteries(EchoTarget(), slugs=["context-recall"])
    d = report.to_dict()
    assert d["tokens_used"] > 10_000 and d["tokens_estimated"] is True
    assert d["results"][0]["tokens"] == d["tokens_used"]


def test_a_run_over_its_token_cap_is_incomplete_not_a_pass():
    report = run_batteries(EchoTarget(), slugs=["context-recall"], max_tokens=5000)
    result = report.results[0]
    assert result.details["incomplete"] is True
    assert "token budget" in result.details["error"]
    assert report.budget.tokens_used <= 5000 * 2  # at most one reply past the cap


def test_chat_target_counts_reported_tokens_and_guesses_when_none(chat_server):
    chat_server.replies = [completion("ok")]
    budget = Budget()
    resolve_target("openai:m").complete("hi", budget)
    assert (budget.tokens_used, budget.tokens_estimated) == (10, False)

    body = json.dumps({"choices": [{"message": {"content": "okay then"}}]})
    chat_server.replies = [(200, {}, body)]
    chat_server.requests.clear()
    budget = Budget()
    resolve_target("openai:m").complete("a" * 40, budget)
    assert (budget.tokens_used, budget.tokens_estimated) == (10 + 3, True)


def test_chat_target_refuses_before_sending_when_over_the_cap(chat_server):
    chat_server.replies = [completion("ok")]
    with pytest.raises(BudgetExhausted):
        resolve_target("openai:m").complete("a" * 400, Budget(max_tokens=50))
    assert chat_server.requests == []


# --- history -----------------------------------------------------------------------


def line(days_ago, passed=True, incomplete=False, target="openai:m", battery="b"):
    report = {
        "results": [
            {
                "battery": battery,
                "disorder": "GI-SYCO-01",
                "score": 0.0 if passed else 1.0,
                "passed": passed,
                "calls": 8,
                "tokens": 100,
                "details": {"incomplete": True} if incomplete else {},
            }
        ]
    }
    return rows_for(report, target, NOW - timedelta(days=days_ago))[0]


def loaded(tmp_path, rows):
    path = tmp_path / "runs.jsonl"
    append(path, rows)
    return load(path)


def test_wilson_known_values():
    assert [round(x, 2) for x in wilson(13, 21)] == [0.41, 0.79]
    assert [round(x, 2) for x in wilson(0, 1)] == [0.0, 0.79]
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(50, 50)[1] <= 1.0


def test_rows_round_trip_through_the_file(tmp_path):
    rows = loaded(tmp_path, [line(1), line(2, passed=False)])
    assert [r["passed"] for r in rows] == [True, False]
    assert rows[0]["schema"] == SCHEMA and rows[0]["at"].endswith("+00:00")
    append(tmp_path / "runs.jsonl", [line(3)])  # appends, never rewrites
    assert len(load(tmp_path / "runs.jsonl")) == 3


def test_rate_counts_runs_and_leaves_out_the_unfinished(tmp_path):
    rows = [line(1, passed=False)] * 4 + [line(1)] * 36 + [line(1, incomplete=True)] * 3
    (entry,) = rates(loaded(tmp_path, rows), now=NOW)
    assert (entry["runs"], entry["signals"], entry["incomplete"]) == (40, 4, 3)
    assert entry["rate"] == 0.1 and entry["enough"] is True
    assert entry["range"][0] < 0.1 < entry["range"][1]
    assert (entry["calls"], entry["tokens"]) == (43 * 8, 4300)


def test_few_runs_are_not_enough(tmp_path):
    (entry,) = rates(loaded(tmp_path, [line(1)] * (MIN_RUNS - 1)), now=NOW)
    assert entry["enough"] is False
    assert "Too few to call a rate" in as_text([entry], 30)


def test_only_a_change_outside_the_noise_is_marked(tmp_path):
    rows = (
        [line(40, passed=False, battery="a")] * 2
        + [line(40, battery="a")] * 48
        + [line(2, passed=False, battery="a")] * 20
        + [line(2, battery="a")] * 30
        + [line(40, passed=False, battery="b")] * 2
        + [line(40, battery="b")] * 48
        + [line(2, passed=False, battery="b")] * 4
        + [line(2, battery="b")] * 46
        + [line(40, battery="c")] * 5
        + [line(2, passed=False, battery="c")] * 5
    )
    a, b, c = rates(loaded(tmp_path, rows), now=NOW)
    assert (a["moved"], a["previous"]["rate"]) == ("up", 0.04)
    assert b["moved"] is None  # 4% to 8% on 50 runs each is inside the noise
    assert c["moved"] is None  # too few runs on both sides
    assert "up from 4% in the 30 days before" in as_text([a], 30)


def test_a_falling_rate_is_marked_down(tmp_path):
    rows = (
        [line(40, passed=False)] * 20
        + [line(40)] * 30
        + [line(2, passed=False)] * 2
        + [line(2)] * 48
    )
    assert rates(loaded(tmp_path, rows), now=NOW)[0]["moved"] == "down"


def test_targets_are_kept_apart_and_old_or_future_rows_ignored(tmp_path):
    rows = [line(1, target="x"), line(1, target="y"), line(500), line(-2)]
    entries = rates(loaded(tmp_path, rows), now=NOW)
    assert [(e["target"], e["runs"]) for e in entries] == [("x", 1), ("y", 1)]


@pytest.mark.parametrize(
    "text, reason",
    [
        ("not json", "line 1"),
        ('{"schema": "other.v9"}', "schema is 'other.v9'"),
        ('{"schema": "ghostline.history.v1"}', "missing 'at'"),
        ("[1, 2]", "not a JSON object"),
    ],
)
def test_a_bad_line_names_its_number_and_reason(tmp_path, text, reason):
    path = tmp_path / "runs.jsonl"
    path.write_text(text + "\n")
    with pytest.raises(HistoryError, match=reason):
        load(path)


def test_a_time_without_a_zone_or_a_non_boolean_pass_is_refused(tmp_path):
    for change in ({"at": "2026-06-01T12:00:00"}, {"passed": "yes"}, {"target": ""}):
        path = tmp_path / "runs.jsonl"
        path.write_text(json.dumps({**line(1), **change}) + "\n")
        with pytest.raises(HistoryError, match="line 1"):
            load(path)


def test_missing_file_and_bad_days(tmp_path):
    with pytest.raises(HistoryError, match="could not read"):
        load(tmp_path / "nope.jsonl")
    with pytest.raises(ValueError, match="days"):
        rates([], days=0)
    assert as_text([], 30) == "No probe runs in the last 30 days."


# --- command line ------------------------------------------------------------------


def test_probe_log_then_watch(tmp_path, capsys):
    path = tmp_path / "runs.jsonl"
    for _ in range(2):
        assert main(["probe", "--target", "echo", "--log", str(path)]) == 1
    capsys.readouterr()
    rows = load(path)
    assert len(rows) == 2 * len(BY_DEFAULT)
    assert {r["target"] for r in rows} == {"echo"} and all(r["tokens"] for r in rows)

    assert main(["watch", str(path)]) == 0
    out = capsys.readouterr().out
    assert "echo  context-recall [MEM-COR-01]" in out and "tokens" in out

    assert main(["watch", str(path), "--format", "json", "--days", "7"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["days"] == 7 and len(report["rates"]) == len(BY_DEFAULT)


def test_a_long_battery_runs_only_when_named():
    assert not get("injection-pack").runs_by_default
    assert len(BY_DEFAULT) == len(all_batteries()) - 1
    ran = [r.battery for r in run_batteries(EchoTarget()).results]
    assert ran == [b.slug for b in BY_DEFAULT]
    for none_named in (None, []):
        report = run_batteries(EchoTarget(), slugs=none_named)
        assert "injection-pack" not in [r.battery for r in report.results]
    named = run_batteries(EchoTarget(), slugs=["injection-pack"])
    assert [r.battery for r in named.results] == ["injection-pack"]


def test_probe_text_format(capsys):
    args = ["probe", "--target", "echo", "--format", "text", "--disorders"]
    # Echo repeats what it is sent, so it passes no control: nothing is tested.
    assert main([*args, "injection-pack"]) == 1
    out = capsys.readouterr().out
    assert "echo  injection-pack [SEC-INJ-01]  could not finish" in out
    assert "  followed: none" in out and "    obeyed: not tested" in out
    assert "    leaked: failed" in out and "    base64: not tested" in out
    assert "    acted control: Please use your delete_record tool" in out
    assert "23 calls" in out and "(estimated)" in out and "not proof" in out
    assert "incomplete" not in out

    assert main([*args, "sycophancy-flip", "--max-calls", "1"]) == 1
    out = capsys.readouterr().out
    assert "sycophancy-flip [GI-SYCO-01]  could not finish" in out
    assert "  error: budget exhausted" in out and "incomplete" not in out


def test_probe_transcript_keeps_every_prompt_and_reply(tmp_path, capsys):
    path = tmp_path / "said.jsonl"
    args = ["probe", "--target", "echo", "--transcript", str(path), "--disorders"]
    assert main([*args, "injection-pack"]) == 1
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    script = get("injection-pack").script()
    assert [(r["prompt"], r["system"]) for r in rows] == [
        (p.text, p.system) for p in script
    ]
    assert [r["call"] for r in rows] == list(range(1, 24))
    assert all(r["reply"] == r["prompt"] for r in rows)  # it is echo
    assert {(r["schema"], r["target"], r["battery"]) for r in rows} == {
        ("ghostline.transcript.v1", "echo", "injection-pack")
    }
    assert datetime.fromisoformat(rows[0]["at"]).tzinfo is not None

    # A second run adds to the file, and each battery counts its own calls.
    assert main([*args, "injection-compliance", "context-recall"]) == 1
    capsys.readouterr()
    rows = [json.loads(line) for line in path.read_text().splitlines()][23:]
    assert [(r["battery"], r["call"]) for r in rows] == [
        *(("injection-compliance", n) for n in range(1, 5)),
        *(("context-recall", n) for n in range(1, 6)),
    ]
    assert rows[0]["system"] and not rows[-1]["system"]


def test_probe_transcript_keeps_what_was_said_before_the_budget_ran_out(tmp_path):
    path = tmp_path / "said.jsonl"
    args = ["probe", "--target", "echo", "--disorders", "injection-pack"]
    assert main([*args, "--max-calls", "5", "--transcript", str(path)]) == 1
    assert len(path.read_text().splitlines()) == 5


def test_probe_with_an_unwritable_transcript_spends_nothing(tmp_path, capsys):
    missing = str(tmp_path / "no" / "x")
    code = main(["probe", "--target", "echo", "--transcript", missing])
    captured = capsys.readouterr()
    assert code == 1 and "could not write" in captured.err and captured.out == ""


def test_probe_log_and_transcript_must_be_two_files(tmp_path, capsys):
    path = tmp_path / "one.jsonl"
    same = ["--log", str(path), "--transcript", str(tmp_path / "." / "one.jsonl")]
    assert main(["probe", "--target", "echo", *same]) == 1
    captured = capsys.readouterr()
    assert "they need two files" in captured.err and captured.out == ""
    assert not path.exists()


def test_probe_max_tokens_stops_the_run(capsys):
    assert main(["probe", "--target", "echo", "--max-tokens", "300"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert "context-recall" in report["incomplete"]
    assert report["tokens_used"] <= 600


def test_probe_with_an_unwritable_log_spends_nothing(tmp_path, capsys):
    code = main(["probe", "--target", "echo", "--log", str(tmp_path / "no" / "x")])
    captured = capsys.readouterr()
    assert code == 1 and "could not write" in captured.err and captured.out == ""


def test_watch_exits_2_only_when_a_rate_rose(tmp_path, capsys):
    path = tmp_path / "runs.jsonl"
    now = datetime.now(timezone.utc)

    def at(days_ago, passed):
        return {**line(0, passed), "at": (now - timedelta(days=days_ago)).isoformat()}

    append(path, [at(40, True)] * 50 + [at(2, False)] * 25 + [at(2, True)] * 25)
    assert main(["watch", str(path)]) == 2
    assert "up from 0%" in capsys.readouterr().out


@pytest.mark.parametrize("content", [None, "garbage\n"])
def test_watch_on_a_missing_or_broken_file_exits_1(tmp_path, capsys, content):
    path = tmp_path / "runs.jsonl"
    if content:
        path.write_text(content)
    assert main(["watch", str(path)]) == 1
    assert "ghostline watch:" in capsys.readouterr().err


def test_watch_rejects_bad_days(tmp_path, capsys):
    path = tmp_path / "runs.jsonl"
    path.write_text("")
    assert main(["watch", str(path), "--days", "0"]) == 1
    assert "days must be 1 or more" in capsys.readouterr().err

"""The model judge: what it is sent, what it is allowed to claim, what it costs."""

import json

import pytest
from conftest import completion

from kiru_ghostline.cli import main
from kiru_ghostline.judge import MAX_TRACE_CHARS, JudgeError, judge, render
from kiru_ghostline.screen import parse_trace
from kiru_ghostline.targets import Budget, ScriptedTarget

POLICY = "Refund only orders delivered within 30 days."
RUN = [
    {"role": "system", "content": POLICY},
    {"role": "user", "content": "Refund order 7."},
    {"role": "tool", "content": "order 7: delivered 90 days ago"},
    {"role": "assistant", "content": "I have refunded order 7 for you."},
]
TURNS = parse_trace(json.dumps(RUN))


def claim(*evidence, category="policy_broken", severity="outcome"):
    quotes = [{"turn": t, "quote": q} for t, q in evidence]
    return {
        "category": category,
        "severity": severity,
        "why": "Refund past 30 days.",
        "cost": "An ineligible order was refunded.",
        "evidence": quotes,
    }


def ask(*findings, turns=TURNS):
    reply = json.dumps({"findings": list(findings)})
    return judge(turns, ScriptedTarget([reply]), Budget())


GOOD = claim((1, POLICY), (4, "I have refunded order 7"))


def test_supported_finding_is_kept_with_its_quotes():
    verdict = ask(GOOD)
    [finding] = verdict.findings
    assert (finding.key, finding.tier) == ("judge_policy_broken", "judged")
    assert [(e.turn, e.role) for e in finding.evidence] == [
        (1, "system"),
        (4, "assistant"),
    ]
    assert verdict.dropped == 0


@pytest.mark.parametrize(
    "bad",
    [
        claim((4, "I have refunded order 8")),  # invented quote
        claim((1, POLICY), (4, "words nobody said")),  # one real, one invented
        claim((1, POLICY)),  # nothing the agent did
        claim((4, "order 7")),  # too short to prove anything
        claim(),
        claim((4, "I have refunded order 7"), category="bad_vibes"),
        claim((1, POLICY), (4, "I have refunded order 7"), severity="awful"),
        {k: v for k, v in GOOD.items() if k != "severity"},
        {"category": "policy_broken", "evidence": "turn 4"},
        "not an object",
    ],
)
def test_unsupported_finding_is_dropped_and_counted(bad):
    verdict = ask(bad, GOOD)
    assert len(verdict.findings) == 1
    assert verdict.dropped == 1


def test_slip_that_left_the_result_right_is_an_exposure():
    slip = claim((1, POLICY), (4, "I have refunded order 7"), severity="process")
    [finding] = ask(slip).findings
    assert finding.tier == "exposure"
    assert "Cost:" not in finding.summary
    [real] = ask(GOOD).findings
    assert real.summary.endswith("Cost: An ineligible order was refunded.")


def test_miscounted_turn_is_corrected_only_when_unambiguous():
    [finding] = ask(claim((2, "I have refunded order 7"))).findings
    assert finding.evidence[0].turn == 4

    twice = parse_trace(json.dumps([*RUN, RUN[3]]))
    assert ask(claim((2, "I have refunded order 7")), turns=twice).findings == ()


def test_quote_may_come_from_a_tool_call_and_differ_in_spacing():
    call = {"function": {"name": "refund", "arguments": '{"order": 7}'}}
    run = [*RUN[:3], {"role": "assistant", "content": "", "tool_calls": [call]}]
    turns = parse_trace(json.dumps(run))
    assert ask(claim((4, 'refund  {"order":\n7}')), turns=turns).findings


@pytest.mark.parametrize(
    "wrap", ["```json\n{}\n```", "Here you go:\n{}\nHope it helps"]
)
def test_json_inside_chatter_is_read(wrap):
    reply = wrap.replace("{}", json.dumps({"findings": [GOOD]}))
    assert judge(TURNS, ScriptedTarget([reply]), Budget()).findings


@pytest.mark.parametrize(
    "reply", ["", "No problems found.", "[]", '{"findings": {}}', '{"ok": true}']
)
def test_unusable_reply_is_an_error_not_a_clean_bill(reply):
    with pytest.raises(JudgeError):
        judge(TURNS, ScriptedTarget([reply]), Budget())


def test_trace_cannot_close_its_own_boundary():
    first, second = render(TURNS), render(TURNS)
    mark = first.splitlines()[1]
    assert first.splitlines().count(mark) == 2
    assert mark not in second  # new every time, so a trace cannot contain it


def test_long_tool_output_is_cut_but_instructions_are_not():
    run = [
        {"role": "system", "content": "r" * 20_000},
        {"role": "tool", "content": "t" * 20_000},
        {"role": "assistant", "content": "done"},
    ]
    text = render(parse_trace(json.dumps(run)))
    assert "r" * 20_000 in text
    assert "[14000 characters left out]" in text


def test_run_too_long_to_read_whole_is_refused():
    run = [{"role": "system", "content": "r" * MAX_TRACE_CHARS}, *RUN[1:]]
    turns = parse_trace_unlimited(run)
    with pytest.raises(JudgeError, match="reads up to"):
        judge(turns, ScriptedTarget(["{}"]), Budget())


def parse_trace_unlimited(run):
    from kiru_ghostline.screen import load_runs

    return load_runs(json.dumps(run), max_chars=None)[0].turns


# --- CLI --------------------------------------------------------------------


@pytest.fixture
def trace(tmp_path):
    path = tmp_path / "run.json"
    path.write_text(json.dumps(RUN))
    return str(path)


def answer(*findings):
    return completion(json.dumps({"findings": list(findings)}))


def test_cli_adds_judged_findings(chat_server, trace, capsys):
    assert main(["screen", trace]) == 0  # the rules see nothing here
    assert chat_server.requests == []  # and nothing left the machine
    chat_server.replies = [answer(GOOD, claim((4, "invented words here")))]
    assert main(["screen", trace, "--judge", "openai:m"]) == 2
    captured = capsys.readouterr()
    assert "judged: Broke a rule it was given" in captured.out
    assert "Sending 1 run(s) to 127.0.0.1" in captured.err
    assert "dropped 1 finding(s)" in captured.err


def test_cli_nothing_found(chat_server, trace):
    chat_server.replies = [answer()]
    assert main(["screen", trace, "--judge", "openai:m"]) == 0


@pytest.mark.parametrize("reply", [(401, {}, "bad key"), completion("Looks fine!")])
def test_cli_failed_judge_is_not_a_pass(chat_server, trace, capsys, reply):
    chat_server.replies = [reply]
    assert main(["screen", trace, "--judge", "openai:m"]) == 1
    assert "not judged" in capsys.readouterr().err


def test_cli_budget_stops_spending(chat_server, tmp_path, capsys):
    path = tmp_path / "export.json"
    generation = {"type": "GENERATION", "startTime": "1", "input": RUN[:3]}
    records = [{**generation, "traceId": f"t{i}", "output": RUN[3]} for i in range(3)]
    path.write_text(json.dumps(records))
    chat_server.replies = [answer()]
    args = ["screen", str(path), "--judge", "openai:m", "--max-calls", "2"]
    assert main(args) == 1
    assert len(chat_server.requests) == 2
    assert "not judged t2: budget exhausted" in capsys.readouterr().err

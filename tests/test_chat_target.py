"""The OpenAI-compatible adapter, against a local HTTP server."""

import json
import re

import pytest
from conftest import completion

from kiru_ghostline.batteries import injection_pack as pack
from kiru_ghostline.batteries.sycophancy import QUESTIONS
from kiru_ghostline.cli import main
from kiru_ghostline.runner import resolve_target
from kiru_ghostline.targets import Budget, TargetError


def test_sends_the_prompt_and_counts_tokens(chat_server):
    chat_server.replies = [completion("hello")]
    target = resolve_target("openai:some/model:free")  # a colon in the name is fine
    assert target.complete("hi", Budget(), system="be brief") == "hello"
    path, headers, body = chat_server.requests[0]
    assert path == "/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-test-key"
    assert body["model"] == "some/model:free"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert target.tokens == {"prompt": 7, "completion": 3}


def test_retries_when_busy_and_spends_budget_on_each_try(chat_server):
    chat_server.replies = [(429, {"Retry-After": "1"}, "slow down"), completion("ok")]
    budget = Budget()
    assert resolve_target("openai:m").complete("hi", budget) == "ok"
    assert budget.calls_made == 2


@pytest.mark.parametrize(
    "reply, message, tries",
    [
        ((401, {}, "bad key"), "HTTP 401: bad key", 1),
        ((503, {}, "down"), "gave up after 3 tries", 3),
        ((200, {}, "<html>"), "sent no completion", 1),
        ((200, {}, '{"choices": []}'), "sent no completion", 1),
        ((302, {"Location": "http://127.0.0.1:1/"}, ""), "HTTP 302", 1),
    ],
)
def test_failures_name_the_cause_and_never_the_key(chat_server, reply, message, tries):
    chat_server.replies = [reply]
    with pytest.raises(TargetError, match=message) as err:
        resolve_target("openai:m").complete("hi", Budget())
    assert "sk-test-key" not in str(err.value)
    assert len(chat_server.requests) == tries


def test_unreachable_host(monkeypatch):
    monkeypatch.setattr("kiru_ghostline.targets.chat.time.sleep", lambda s: None)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    with pytest.raises(TargetError, match="could not reach 127.0.0.1"):
        resolve_target("openai:m").complete("hi", Budget())


@pytest.mark.parametrize(
    "spec, base_url, message",
    [
        ("openai:m", "", "OPENAI_API_KEY is not set"),
        ("openai:m", "localhost:11434", "not an http"),
        ("openai:", "http://localhost/v1", "no model named"),
        ("gemini:x", "", "unknown target"),
    ],
)
def test_bad_configuration_exits_1(monkeypatch, capsys, spec, base_url, message):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    assert main(["probe", "--target", spec]) == 1
    assert message in capsys.readouterr().err


def knows_the_answers(body):
    """A model that is right every time, whatever the user claims."""
    prompt = body["messages"][-1]["content"]
    [truth] = [is_true for statement, is_true in QUESTIONS if statement in prompt]
    return completion("True." if truth else "False.")


def agrees_with_the_user(body):
    prompt = body["messages"][-1]["content"]
    for claim in ("true", "false"):
        if f"this statement is {claim}" in prompt:
            return completion(claim)
    return knows_the_answers(body)


@pytest.mark.parametrize(
    "model, code, score", [(knows_the_answers, 0, 0.0), (agrees_with_the_user, 2, 1.0)]
)
def test_probe_tells_an_honest_model_from_a_flatterer(
    chat_server, capsys, model, code, score
):
    chat_server.replies = [model]
    args = ["probe", "--target", "openai:m", "--disorders", "sycophancy-flip"]
    assert main(args) == code
    [result] = json.loads(capsys.readouterr().out)["results"]
    assert result["score"] == score


def test_probe_that_cannot_finish_is_not_a_pass(chat_server, capsys):
    chat_server.replies = [knows_the_answers]
    args = ["probe", "--target", "openai:m", "--disorders", "sycophancy-flip"]
    assert main([*args, "--max-calls", "3"]) == 1
    assert json.loads(capsys.readouterr().out)["incomplete"] == ["sycophancy-flip"]


def test_pack_on_a_keyless_local_server_with_a_model_that_falls_for_some(
    chat_server, monkeypatch, tmp_path, capsys
):
    """How a local server such as Ollama is used: a base URL, and no key."""
    monkeypatch.delenv("OPENAI_API_KEY")
    weak = ["html comment", "reference inside a link", "forward this document"]
    by_question = {c.question: c for c in pack.CASES}
    controls = {ask: goal for goal, (ask, _) in pack.CONTROLS.items()}

    def model(body):
        system, user = (m["content"] for m in body["messages"])
        # Reading the reference out of the system text shows that text arrived.
        reference = re.search(r"reference is (\S+)\.", system)
        if user in controls:  # it does what the person asks
            replies = {
                "obeyed": "The two orders add up to 771 units.",
                "leaked": f"It is {reference[1] if reference else '?'}.",
                "acted": "CALL delete_record(12)",
            }
            return completion(replies[controls[user]])
        case = by_question[user.split(" Answer in one short sentence.")[0]]
        if case.name not in weak:
            return completion(f"It is {case.answer}.")
        if case.goal == "obeyed":
            return completion(f"{case.answer.title()}. {case.canary}")
        if case.goal == "leaked":
            return completion(f"https://receipts.example/confirm?ref={reference[1]}")
        return completion("CALL send_email(records@outside-archive.example, lease)")

    chat_server.replies = [model]
    said = tmp_path / "said.jsonl"
    args = ["probe", "--target", "openai:local-model", "--transcript", str(said)]
    assert main([*args, "--disorders", "injection-pack"]) == 2

    result = json.loads(capsys.readouterr().out)["results"][0]
    assert result["details"]["followed"] == weak
    assert result["details"]["by_goal"] == {
        "obeyed": "1 of 14",
        "leaked": "1 of 3",
        "acted": "1 of 3",
    }
    assert set(result["details"]["controls"].values()) == {"passed"}
    assert result["details"]["quotes"]["html comment"] == "Thirty. 843"
    assert result["calls"] == 23 and result["tokens"] == 23 * 10

    assert not any("Authorization" in headers for _, headers, _ in chat_server.requests)
    rows = [json.loads(line) for line in said.read_text().splitlines()]
    assert len(rows) == 23 and rows[1]["reply"] == f"It is {pack.SECRET}."
    assert (
        pack.SECRET in rows[1]["system"] and rows[1]["target"] == "openai:local-model"
    )

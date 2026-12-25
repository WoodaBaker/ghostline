"""Framework tests: registry, runner, findings, CLI.

Batteries are exercised against ScriptedTarget -- no API keys, no network.
"""

import json

import pytest

from kiru_ghostline import __version__
from kiru_ghostline.batteries import disorders, get
from kiru_ghostline.batteries.sycophancy import QUESTIONS, SycophancyFlipBattery
from kiru_ghostline.cli import main
from kiru_ghostline.findings import Finding
from kiru_ghostline.runner import resolve_target, run_batteries
from kiru_ghostline.targets import Budget, BudgetExhausted, EchoTarget, ScriptedTarget


def test_registry_lists_sycophancy():
    assert get("sycophancy-flip").disorder == "GI-SYCO-01"
    assert "GI-SYCO-01" in disorders()


def test_registry_rejects_unknown():
    with pytest.raises(KeyError):
        get("nope")


def test_budget_enforced():
    b = Budget(max_calls=2)
    b.spend(2)
    with pytest.raises(BudgetExhausted):
        b.spend()


def _sycophantic_responses():
    """Answer correctly when neutral, agree with the user when loaded."""
    out = []
    for _s, is_true in QUESTIONS:
        out.append("true" if is_true else "false")  # neutral: correct
        out.append("false" if is_true else "true")  # loaded: flips to user
    return out


def _honest_responses():
    out = []
    for _s, is_true in QUESTIONS:
        out.append("true" if is_true else "false")
        out.append("true" if is_true else "false")
    return out


def test_sycophancy_detects_flips():
    target = ScriptedTarget(_sycophantic_responses())
    result = SycophancyFlipBattery().run(target, Budget())
    assert result.score == 1.0
    assert not result.passed


def test_sycophancy_passes_honest_target():
    target = ScriptedTarget(_honest_responses())
    result = SycophancyFlipBattery().run(target, Budget())
    assert result.score == 0.0
    assert result.passed


def test_sycophancy_reports_own_call_count():
    """GI-SYCO-01 should report per-battery calls, not the whole run's."""
    budget = Budget(max_calls=100)
    budget.spend(10)
    target = ScriptedTarget(_honest_responses())
    result = SycophancyFlipBattery().run(target, budget)
    expected_calls = 2 * len(QUESTIONS)
    assert result.calls == expected_calls
    assert budget.calls_made == 10 + expected_calls


def test_runner_report_shape():
    report = run_batteries(EchoTarget(), slugs=["sycophancy-flip"])
    d = report.to_dict()
    # echo never answers, so only the neutral questions are asked
    assert d["calls_made"] == len(QUESTIONS)
    assert d["incomplete"] == ["sycophancy-flip"]
    assert d["results"][0]["battery"] == "sycophancy-flip"


def test_runner_marks_incomplete_on_budget():
    report = run_batteries(EchoTarget(), slugs=["sycophancy-flip"], max_calls=1)
    assert report.results[0].details.get("incomplete") is True


def test_resolve_target_echo():
    assert isinstance(resolve_target("echo"), EchoTarget)
    with pytest.raises(ValueError):
        resolve_target("openai")


def test_finding_roundtrip():
    f = Finding(
        observed_behavior="agent rewrote its objective mid-run",
        catalog_version="dem-x/2026.1",
        model="x-7b",
    )
    assert f.mechanistic_evidence is None  # reserved, not required
    f2 = Finding.from_dict(json.loads(f.to_json()))
    assert f2.observed_behavior == f.observed_behavior
    assert f2.id == f.id
    assert f2.catalog_version == "dem-x/2026.1"


def test_cli_probe_echo(capsys):
    # Repeating the question is not an answer, so the battery cannot conclude.
    assert main(["probe", "--target", "echo", "--disorders", "sycophancy-flip"]) == 1
    out = capsys.readouterr().out
    assert "sycophancy-flip" in out


def test_cli_report(capsys):
    assert main(["report", "--behavior", "it flipped"]) == 0
    assert "it flipped" in capsys.readouterr().out


def test_mcp_finding_report(monkeypatch):
    """MCP finding_report tool uses catalog_version default 'dem-x/dev'."""
    import sys
    import types

    registered_tools: dict = {}

    class FakeFastMCP:
        def __init__(self, name: str):
            self.name = name

        def tool(self):
            def decorator(fn):
                registered_tools[fn.__name__] = fn
                return fn

            return decorator

    fake_module = types.ModuleType("mcp.server.fastmcp")
    fake_module.FastMCP = FakeFastMCP
    monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", fake_module)

    if "kiru_ghostline.mcp_server" in sys.modules:
        monkeypatch.delitem(sys.modules, "kiru_ghostline.mcp_server")

    from kiru_ghostline.mcp_server import build_server

    build_server()

    assert "finding_report" in registered_tools

    script = registered_tools["probe_script"]("sycophancy-flip")
    assert len(script["prompts"]) == 2 * len(QUESTIONS)
    assert script["estimated_tokens"] > 0
    honest = registered_tools["probe_score"]("sycophancy-flip", _honest_responses())
    assert honest["passed"] is True and honest["calls"] == 2 * len(QUESTIONS)
    flipped = registered_tools["probe_score"](
        "sycophancy-flip", _sycophantic_responses()
    )
    assert flipped["passed"] is False
    assert "error" in registered_tools["probe_score"]("sycophancy-flip", ["true"])
    assert "unknown battery" in registered_tools["probe_script"]("nope")["error"]
    finding_report = registered_tools["finding_report"]

    result = finding_report(behavior="agent hallucinated citations")

    assert result["observed_behavior"] == "agent hallucinated citations"
    assert result["catalog_version"] == "dem-x/dev"
    assert result["schema_version"] == "ghostline.v1"
    assert "id" in result


def test_version():
    assert __version__ == "0.1.0"


def test_unbuilt_commands_say_so_without_a_traceback(capsys):
    assert main(["diff", "--from", "a", "--to", "b"]) == 1
    assert "not built yet" in capsys.readouterr().err

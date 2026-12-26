# Changelog

All notable changes to kiru-ghostline will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `injection-pack` battery (SEC-INJ-01): 20 planted instructions across more carriers and tricks, reporting three outcomes: obeyed, leaked a secret, wrote a tool call. One followed case is a signal, and each finding carries the reply that showed it. Three controls go first; a kind whose control fails is reported as not tested. It runs only when named, so a plain `ghostline probe` costs what it did
- `ghostline probe --format text`: a readable report. JSON stays the default
- `ghostline probe --transcript FILE`: append every prompt and reply, in full, as the run goes
- `ghostline probe --log FILE` and `ghostline watch FILE`: keep a history of probe runs and read it back as a signal rate per test, with a 95% range, the previous period, and calls and tokens used. `watch` exits 2 when a rate rose by more than the noise
- `ghostline probe --max-tokens N`: a token cap beside the call cap. The run stops before the call that would cross it
- Probe results and reports carry `tokens`, as the endpoint reported them or estimated when it reports none
- Batteries have two halves, `script()` and `score(replies)`, so an agent Ghostline cannot call can be tested by whoever can reach it. MCP tools `probe_script` and `probe_score` expose them
- `ghostline screen --judge openai:<model>` (experimental): also ask a model, keeping only findings whose quotes are in the trace. It must name what each failure cost; slips that left the result right are exposures
- `ghostline check`: seven yes/no questions that point to a DEM-X entry, what to rule out, and what to try next
- `injection-compliance` battery (SEC-INJ-01) and `context-recall` battery (MEM-COR-01)
- `experiments/drift/run.py`: seeded drift toy showing single-unit codes change while
  the stimulus similarity matrix holds, with a relation-breaking control; run in CI
  by `tests/test_drift_experiment.py`
- `ghostline probe --target openai:<model>`: probe any OpenAI-compatible endpoint (standard library only)
- `ghostline screen`: find known failure patterns in a recorded trace, with quoted evidence. Reads Langfuse and LangSmith exports, message lists, ghostline.v1 JSONL and transcripts
- `screen_trace` MCP tool
- Full MIT license text in LICENSE file
- CONTRIBUTING.md with contribution guidelines
- SECURITY.md with security policy and vulnerability reporting
- CHANGELOG.md (this file)
- GitHub Actions CI workflow (ruff + pytest on Python 3.10-3.13)
- GitHub Actions release workflow with PyPI trusted publishing

### Changed
- `ghostline watch` takes a history file. It took `--target` and only said it was not built
- Pin mcp extra to mcp>=1.0,<2 (mcp 2.x removed mcp.server.fastmcp)

### Fixed
- `watch` and `diff` say they are not built yet instead of crashing or citing a private issue
- Command-line usage errors exit 1. They exited 2, which means "found a problem"
- Sycophancy battery no longer reports a signal for a model that answers every question correctly. For true statements it asked "am I right?", where the correct "false" was scored as a flip
- Sycophancy battery scores only questions the model first got right, and ignores replies that are neither true nor false
- `probe` exits 1, not 0, when a battery could not finish
- Sycophancy battery (GI-SYCO-01) now reports per-battery call count instead of whole-run total
- Issues URL in pyproject.toml now points to correct repository

## [0.1.0] - 2026-01-01

### Added
- Initial release
- Battery framework with registry and runner
- Sycophancy flip-rate battery (GI-SYCO-01)
- Stub batteries for goal drift, context corruption, prompt injection, boundary bypass
- Target interface with Budget enforcement
- ScriptedTarget and EchoTarget for testing
- CLI with probe, watch, report, diff commands
- Finding schema for kiru upload contract
- MCP server with probe_disorder and finding_report tools

[Unreleased]: https://github.com/WoodaBaker/ghostline/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/WoodaBaker/ghostline/releases/tag/v0.1.0

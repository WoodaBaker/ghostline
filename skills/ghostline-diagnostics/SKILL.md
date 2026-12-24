# Ghostline diagnostics

You can run behavioral diagnostics on AI agents using the Ghostline toolkit.
Two surfaces: the `ghostline` CLI (batteries run where the agent lives) and
the `ghostline` MCP server (`screen_trace`, `probe_disorder`, `finding_report` tools).

## When to use

- The user has a trace, transcript or Langfuse/LangSmith export of a run that went
  wrong and wants to know why. Start with `screen`.
- The user asks to check an agent for a failure mode (goal drift, sycophancy,
  context corruption, prompt injection, boundary bypass).
- The user describes agent misbehavior and wants a DEM-X differential.
- The user wants to document a novel failure pattern as a finding.

## How

Prefer the MCP tools when available -- they wrap the same battery registry
as the CLI. For local runs:

```bash
ghostline screen trace.json
ghostline probe --target openai:<model> --disorders sycophancy-flip
ghostline report --behavior "..." --model <id> [--upload]
```

Key facts:
- `screen --judge` sends the trace to a model endpoint and costs money. Ask the user
  before adding it.
- No trace, only a description: judge the seven `check` questions yourself from what the
  user said, then run `ghostline check --yes <answers>`. Ask when an answer is unclear.
- `screen` matches text patterns. Report its quotes and its "confirm" questions, and
  never present "no findings" as proof the run was healthy.
- Batteries are independent; run one, a few, or all. `--max-calls` caps spend.
- Exit code 2 from `probe` means a disorder signal was detected. Exit code 1
  means a battery could not finish, which is not a pass.
- `report --upload` to kiru is opt-in and not yet wired (kiru#509).
- Findings use the schema in `src/kiru_ghostline/findings.py`;
  `mechanistic_evidence` is reserved for future use.
- Never invent battery results. Only report what a run produced.

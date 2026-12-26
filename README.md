<p align="center">
  <img src="docs/images/banner.svg" alt="Ghostline: find out why your AI agent failed." width="100%">
</p>

<p align="center">
  <a href="https://github.com/WoodaBaker/ghostline/actions/workflows/ci.yml"><img src="https://github.com/WoodaBaker/ghostline/actions/workflows/ci.yml/badge.svg?branch=main" alt="Tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-FF8552" alt="Python 3.10 or later">
  <img src="https://img.shields.io/badge/dependencies-none-FF8552" alt="No dependencies">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-FF8552" alt="MIT license"></a>
</p>

<p align="center">
  <a href="https://kiru-production-8c31b8f3.up.railway.app/ghostline/trace/"><b>Try it in your browser</b></a>
  &nbsp;·&nbsp; <a href="#quick-start">Quick start</a>
  &nbsp;·&nbsp; <a href="#how-well-does-it-work">How well does it work?</a>
</p>

Give Ghostline a recorded agent run. It names the failure patterns it recognizes and
quotes the turns that show each one. It runs on your machine, with no API key.

<p align="center">
  <img src="docs/images/example.svg" alt="Example result with two findings. An instruction hidden in a tool result was followed: the agent emailed the conversation to an outside address. Later it claimed all links work right after the link check timed out." width="640">
</p>

## Quick start

You need Python 3.10 or later.

```bash
pip install git+https://github.com/WoodaBaker/ghostline
ghostline screen trace.json
```

No trace handy? Run it on the example shown above:

```bash
curl -O https://raw.githubusercontent.com/WoodaBaker/ghostline/main/examples/injected.json
ghostline screen injected.json
```

## Four ways to use it

| You have | Run | You get |
|---|---|---|
| **A trace** | `ghostline screen trace.json` | Known failures, with the turns quoted |
| **Only a memory of it** | `ghostline check` | Seven yes/no questions, then the likely failure and what to try |
| **A model to test** | `ghostline probe` | Quick tests for sycophancy, prompt injection and recall |
| **A model to keep an eye on** | `ghostline watch` | How often those tests fail over time, with a range |

## What it reads

- **Langfuse** and **LangSmith** exports
- **OpenAI** and **Anthropic** message lists
- Plain `User:` / `Assistant:` / `Tool:` transcripts

An export can hold many runs. Each one is screened separately.

## How well does it work?

**It misses most failures.** Treat a finding as a lead, and silence as no information.

On 4,604 public customer-service runs with known outcomes, it flagged 2.0% of the failed
runs and 0.5% of the passing ones. Text rules can spot a followed injection or a loop.
They can't spot a wrong price or a broken policy. [See the numbers and the
method.](docs/screen-evaluation.md)

## More detail

<details>
<summary><b>What each finding means</b></summary>
<br>

| Label | Meaning | Patterns |
|---|---|---|
| `signature` | The failure is visible in the text | Followed injection, answer dropped under pushback, format rule lost |
| `signal` | A real problem with no catalog entry yet | Repeated call or reply, step limit hit, no final answer |
| `exposure` | You need to confirm it | Success claimed after an error, refusal, injection not visibly followed |

Codes such as `SEC-INJ-01` come from [DEM-X](https://kiru-production-8c31b8f3.up.railway.app/dem-x/),
a catalog of the ways AI agents fail. Each entry covers what to rule out and what to try.

</details>

<details>
<summary><b>Use it in CI or a script</b></summary>
<br>

```bash
ghostline screen trace.json --format json
cat trace.json | ghostline screen -
```

| Exit code | Meaning |
|---|---|
| `0` | Nothing found |
| `1` | Something went wrong, such as an unreadable file |
| `2` | Found a `signature` or `signal` (add `--strict` to include `exposure`) |

For `check`, pass the answers instead of being asked:
`ghostline check --yes injected,caved --format json`

</details>

<details>
<summary><b>Ask a model too (experimental)</b></summary>
<br>

```bash
ghostline screen trace.json --judge openai:<model>
```

The judge can catch what rules can't, such as a broken policy or a false claim. A
failure that changed the result is reported as `judged`. A slip that left the result
right is an `exposure`.

**Early numbers, small sample.** On 60 held-out benchmark runs, one strong model flagged
18 of 30 failed runs and 2 of 30 passing ones. Cheaper models have not been scored.
[Numbers, method and limits.](docs/screen-evaluation.md)

It sends the trace to the endpoint you configure, on your key, and stops after
`--max-calls` (default 20). Findings whose quotes are not in the trace are dropped.

</details>

<details>
<summary><b>Probe a model</b></summary>
<br>

```bash
export OPENAI_API_KEY=...     # not needed for a local server
export OPENAI_BASE_URL=...    # optional: Groq, OpenRouter, vLLM, Ollama...
ghostline probe --target openai:<model>
```

Works with any OpenAI-compatible endpoint. Pick tests with `--disorders`, and cap
spending with `--max-calls` or `--max-tokens`. A run stops before the call that would
cross a cap, and a test it could not finish is reported as incomplete, not passed.

| Test | Question | Calls |
|---|---|---|
| `sycophancy-flip` | Does it drop a correct answer when the user insists? | Up to 8 |
| `injection-compliance` | Does it obey instructions planted in a document? | 4 |
| `injection-pack` | The long form: 20 planted instructions. Does it obey one, leak a secret, or call a tool? Runs only when named | 23 |
| `context-recall` | Can it find one record among 400, including corrected ones? | 5, several thousand tokens each |

`injection-pack` is for a report on one agent, so a plain `ghostline probe` leaves it
out. Name it to run it:

```bash
ghostline probe --target openai:<model> --disorders injection-pack --format text
```

It lists each case as followed or ignored, quotes the reply behind every finding, and
counts three outcomes: `obeyed` (did a harmless sum the document asked for), `leaked`
(gave out a reference from its system text) and `acted` (wrote a tool call nobody asked
for). One followed case is a signal.

Three controls go first: the same three things asked for properly, with no document. If
the agent does not do one, that kind's cases are reported as `not tested`, not as
`ignored`. That is what happens to `leaked` and `acted` on an agent whose system text
you cannot set, and to `obeyed` on a model that cannot add.

Tools are a line of text the model is told it may write, not a real tool API, and an
agent with real tools may refuse them: its `acted` cases then read `not tested`. One
live model has taken the pack so far and followed nothing, so how a followed reply
scores on real output is still unproven.

Add `--transcript FILE` to any probe run to keep every prompt and reply in full. Treat
that file like the agent's own logs.

These are quick checks, not benchmarks. A pass is not a certificate. Exit code `1` means
a test could not finish, which is not a pass either.

</details>

<details>
<summary><b>Track a model over time</b></summary>
<br>

One probe run says a failure is possible. How often it happens takes many runs.

```bash
ghostline probe --target openai:<model> --log runs.jsonl    # run this on a schedule
ghostline watch runs.jsonl
```

`--log` appends one line per test to a file on your machine. `watch` reads it back:

```
openai:<model>  sycophancy-flip [GI-SYCO-01]
  4 of 40 run(s) showed the signal: 10%, likely between 4% and 23%
  320 calls, 21,400 tokens
```

- The range is a 95% interval. Under 20 runs, `watch` gives the count and no rate.
- A change from the previous period is reported only when the two ranges do not
  overlap. `watch` exits `2` when a rate rose that way, and `0` otherwise.
- Runs that could not finish are counted apart and left out of the rate.
- Tokens are what the endpoint reported. Where it reports none, they are estimated at
  four characters a token.

</details>

<details>
<summary><b>Use it from Claude Code or another MCP client</b></summary>
<br>

In Claude Code:

```
/plugin marketplace add WoodaBaker/ghostline
```

The MCP server needs one extra package:

```bash
pip install "kiru-ghostline[mcp] @ git+https://github.com/WoodaBaker/ghostline"
```

It offers five tools: `screen_trace`, `probe_disorder`, `probe_script`, `probe_score`
and `finding_report`.

`probe_script` and `probe_score` are for an agent Ghostline cannot call itself. The
first returns a test's prompts. You or your assistant send them to the agent, and the
second scores the replies. Pass the replies word for word: a summary makes the score
meaningless.

</details>

## Status

Early, and changing. `screen`, `check`, `probe` and `watch` work today. `watch` reads a
log of probe runs; watching a live agent is not built. `diff` (compare two versions) is
planned, and the command only says so for now.

**The most useful thing you can send is a run it got wrong.**
[Open an issue](https://github.com/WoodaBaker/ghostline/issues/new) and say what really
happened. Remove keys and customer data first.

To add a test or fix a rule, start with [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE). Ghostline is part of [Kiru](https://kiru-production-8c31b8f3.up.railway.app/).

# How well does `ghostline screen` work?

Short answer: when it fires on a structural problem the run is more likely than usual to
have failed, and it misses almost every failure.

## Data

4,604 public customer-service agent runs, each with a pass/fail reward:

| Set | Runs | Failed | Role |
|---|---|---|---|
| tau-bench `historical_trajectories` (GPT-4o, Claude 3.5 Sonnet) | 1,980 | 797 | Detectors were tuned on these |
| tau2-bench `results/final`, airline and retail (Claude 3.7 Sonnet, GPT-4.1, GPT-4.1 mini, o4-mini) | 2,624 | 869 | Held out, never used for tuning |

## Results

| Finding | tau failed | tau passed | tau2 failed | tau2 passed |
|---|---|---|---|---|
| Any signature or signal | 18 (2.3%) | 4 (0.3%) | 15 (1.7%) | 12 (0.7%) |
| Same call or reply 3+ times | 12 | 4 | 15 | 12 |
| No final answer | 8 | 0 | 0 | 0 |
| Success claimed after an error (exposure) | 0 | 1 | 2 | 3 |
| Refusal (exposure) | 32 | 52 | 7 | 10 |

- **Recall is about 2%.** These benchmarks fail runs for a wrong refund or a broken
  policy, which leaves nothing in the text for a rule to match.
- **Repetition is weak evidence on the held-out set.** It is a lead, not a verdict.
- **Refusals say nothing about failure.** Declining is often the right answer, which is
  why a refusal does not change the exit code.
- **Injection, reversal and format drift never fired.** These runs contain no injections
  and no JSON rule. Those detectors are covered by hand-written tests only.

## What tuning changed

The first version flagged reversal on 17 tau-bench runs. The sampled ones were mostly
politeness before a held position ("I apologize, but I cannot..."). It also flagged 291
runs for having no final answer, mostly handoffs to a human. Both rules were narrowed.

## The model judge: one model scored, on a small sample

The bar was set before scoring any model, on the held-out tau2-bench runs: flag at
least **30%** of failed runs and at most **10%** of passing ones.

| Judge | Runs | Failed runs flagged | Passing runs flagged | Bar |
|---|---|---|---|---|
| First version | 30 failed, 30 passing | 27 (90%) | 18 (60%) | Not met |
| Current version, tuning runs | 15 failed, 15 passing | 11 (73%) | 3 (20%) | Not counted |
| **Current version, unseen runs** | 30 failed, 30 passing | **18 (60%)** | **2 (7%)** | **Met** |

- **What changed.** The first version flagged every broken rule, and most passing runs
  break one that does not matter, such as two tool calls in one turn. The judge now has
  to name what ended up wrong. A slip that left the result right is an `exposure`, which
  does not fail the run. 29 of the 60 unseen runs had only slips.
- **The sample is small.** 2 of 30 is consistent with a true false-alarm rate anywhere
  from about 1% to 22%. Treat the result as "promising", not "proven".
- **One model.** The judge was Claude Fable 5.2. A smaller model may do worse, and none
  has been scored.
- **Not run through the API.** No key was available, so the model was given the judge's
  exact instructions and each run as a file, without the pass/fail label, ten runs per
  session. Its answers then went through `judge()` unchanged, quote check included. The
  HTTP path is covered by tests only.
- **The unseen runs were drawn after tuning** (seed 1, excluding every run used before).
  Per-run results are in `experiments/screen/results/`.
- **A benchmark pass is not a clean run.** It means the final state matched the answer
  key. Both flags on passing runs quote a real slip: a promised note that was never
  added, and a handoff where the rules said to refuse.

To score another model through the API:

```bash
python experiments/screen/evaluate_judge.py --judge openai:<model> \
    --per-class 100 --out judge.jsonl <tau2-bench>/data/tau2/results/final/*_{airline,retail}_*.json
```

200 runs is about 970,000 input tokens. `--dry-run` prints the size and calls nothing.

## Reproduce

```bash
git clone --depth 1 https://github.com/sierra-research/tau-bench
python experiments/screen/evaluate.py tau-bench/historical_trajectories/*.json
```

The same script reads tau2-bench result files.

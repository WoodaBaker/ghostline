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

## Reproduce

```bash
git clone --depth 1 https://github.com/sierra-research/tau-bench
python experiments/screen/evaluate.py tau-bench/historical_trajectories/*.json
```

The same script reads tau2-bench result files.

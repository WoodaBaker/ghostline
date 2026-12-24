"""Score `--judge` on public agent runs that carry a pass/fail reward.

    python experiments/screen/evaluate_judge.py --judge openai:<model> \\
        --per-class 100 --out judge.jsonl tau2-results/*.json

Draws the same number of failed and passing runs with a fixed seed, asks the
judge about each, and prints how often it flagged them. Results are appended to
--out as they arrive, so an interrupted run picks up where it stopped.

Costs money. --dry-run prints the size of the job and calls nothing.

The bar was set before any judge was scored: on the held-out tau2-bench runs,
flag at least 30% of failed runs and at most 10% of passing ones.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from evaluate import labeled_runs

from kiru_ghostline.judge import JudgeError, judge, render
from kiru_ghostline.runner import resolve_target
from kiru_ghostline.screen import load_runs
from kiru_ghostline.targets import Budget, BudgetExhausted, TargetError

MIN_CAUGHT, MAX_FALSE_ALARMS = 0.30, 0.10


def sample(paths, per_class, seed):
    """[(id, turns, passed)], balanced, in an order that does not depend on --out."""
    pools = {True: [], False: []}
    for path in sorted(paths):
        for i, (messages, passed) in enumerate(labeled_runs(path)):
            pools[passed].append((f"{Path(path).stem}#{i}", messages, passed))
    rng = random.Random(seed)
    picked = []
    for passed, pool in pools.items():
        if len(pool) < per_class:
            word = "passing" if passed else "failed"
            raise ValueError(f"only {len(pool)} {word} runs, asked for {per_class}")
        picked += rng.sample(pool, per_class)
    rng.shuffle(picked)  # a run stopped early is still roughly balanced
    for run_id, messages, passed in picked:
        [run] = load_runs(json.dumps(messages), max_chars=None, max_turns=None)
        yield run_id, run.turns, passed


def report(rows):
    total, flagged = Counter(), Counter()
    categories = {True: Counter(), False: Counter()}
    for row in rows:
        total[row["passed"]] += 1
        # Only outcome findings flag a run; process slips are listed, not counted.
        flagged[row["passed"]] += bool(row["findings"])
        categories[row["passed"]].update(set(row["findings"]))
    if not (total[True] and total[False]):
        print("Not enough runs scored to compare.")
        return 1
    caught = flagged[False] / total[False]
    alarms = flagged[True] / total[True]
    print(f"failed runs flagged   {flagged[False]}/{total[False]} ({caught:.0%})")
    print(f"passing runs flagged  {flagged[True]}/{total[True]} ({alarms:.0%})")
    for key in sorted(categories[True] | categories[False]):
        print(f"  {key:22} {categories[False][key]:4} {categories[True][key]:4}")
    print(f"findings dropped for a bad quote: {sum(r['dropped'] for r in rows)}")
    met = caught >= MIN_CAUGHT and alarms <= MAX_FALSE_ALARMS
    print(
        f"bar ({MIN_CAUGHT:.0%} caught, {MAX_FALSE_ALARMS:.0%} false alarms): ", end=""
    )
    print("met" if met else "NOT met")
    return 0 if met else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--judge", required=True, help="openai:<model>")
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    runs = list(sample(args.files, args.per_class, args.seed))
    if args.dry_run:
        chars = sum(len(render(turns)) for _, turns, _ in runs)
        print(f"{len(runs)} calls, about {chars // 4:,} input tokens")
        return 0

    rows = {}
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["judge"] != args.judge or row["seed"] != args.seed:
                raise ValueError(f"{args.out} holds {row['judge']} seed {row['seed']}")
            rows[row["id"]] = row

    target = resolve_target(args.judge)
    budget = Budget(max_calls=len(runs) * 2)  # room for some retries, not for all
    failed = 0
    with args.out.open("a", encoding="utf-8") as out:
        for n, (run_id, turns, passed) in enumerate(runs, start=1):
            if run_id in rows:
                continue
            try:
                verdict = judge(turns, target, budget)
            except (JudgeError, TargetError) as exc:
                failed += 1
                print(f"{run_id}: {exc}", file=sys.stderr)
                if failed >= 5 and not rows:
                    print("Nothing is getting through; stopping.", file=sys.stderr)
                    return 1
                continue
            except BudgetExhausted as exc:
                print(exc, file=sys.stderr)
                break
            row = {
                "id": run_id,
                "judge": args.judge,
                "seed": args.seed,
                "passed": passed,
                "findings": [f.key for f in verdict.findings if f.tier == "judged"],
                "process": [f.key for f in verdict.findings if f.tier != "judged"],
                "dropped": verdict.dropped,
            }
            rows[run_id] = row
            out.write(json.dumps(row) + "\n")
            out.flush()
            if n % 20 == 0:
                print(f"{n}/{len(runs)} {target.tokens}", file=sys.stderr)
    print(f"{len(rows)} scored, {failed} without an answer")
    return report(list(rows.values()))


if __name__ == "__main__":
    sys.exit(main())

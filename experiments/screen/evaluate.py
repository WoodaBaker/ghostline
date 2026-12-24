"""Run the trace screen over public agent runs that carry a pass/fail reward.

    git clone https://github.com/sierra-research/tau-bench
    python experiments/screen/evaluate.py tau-bench/historical_trajectories/*.json

Reads tau-bench trajectories and tau2-bench result files. Prints how often each
finding appears on failed and on passing runs. A useful finding is more common
on the failed ones.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from kiru_ghostline.screen import load_runs, screen


def labeled_runs(path):
    """(messages, passed) for each run in a result file of either benchmark."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "simulations" in data:
        # The agent's rules are stored once per file, outside the messages.
        rules = data["info"]["environment_info"]["policy"]
        system = {"role": "system", "content": rules}
        for run in data["simulations"]:
            yield (
                [system, *run["messages"]],
                (run.get("reward_info") or {}).get("reward") == 1,
            )
    elif isinstance(data, list) and data and "traj" in data[0]:
        for run in data:
            yield run["traj"], run["reward"] == 1
    else:
        raise ValueError(f"{path}: not a tau-bench or tau2-bench result file")


def main(paths):
    if not paths:
        print(__doc__, file=sys.stderr)
        return 1
    total, hits = Counter(), {True: Counter(), False: Counter()}
    for path in paths:
        for messages, passed in labeled_runs(path):
            total[passed] += 1
            [run] = load_runs(json.dumps(messages), max_chars=None, max_turns=None)
            findings = screen(run.turns).findings
            hits[passed].update({f.key for f in findings})
            if any(f.tier != "exposure" for f in findings):
                hits[passed]["ANY signature or signal"] += 1

    print(f"{total[False]} failed runs, {total[True]} passing runs")
    for key in sorted(hits[True] | hits[False]):
        cells = [
            f"{hits[p][key]:4} ({hits[p][key] / max(total[p], 1):.1%})"
            for p in (False, True)
        ]
        print(f"{key:26} failed {cells[0]}  passed {cells[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

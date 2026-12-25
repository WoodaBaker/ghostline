"""Probe history: a log of battery results, and failure rates read from it.

One probe run says a failure is possible. How often it happens needs many
runs, so `ghostline probe --log FILE` appends one line per battery and
`ghostline watch FILE` reads the file back as rates.

The unit is the run, not the question. A battery asks the same few fixed
questions every time, so pooling questions across runs would count the same
evidence again and again and make the range look tighter than it is.

What can mislead, and what is done about it:
  * Few runs. Below MIN_RUNS the range is wide and `enough` is False.
  * Runs that could not finish. They say nothing about the agent, so they are
    counted as `incomplete` and left out of the rate.
  * A change that is noise. `moved` is set only when this period's range and
    the previous period's do not overlap.

Standard library only, and no imports from the rest of the package: Kiru runs
its own copy of this file.
"""

import json
import math
from datetime import datetime, timedelta, timezone

SCHEMA = "ghostline.history.v1"
MIN_RUNS = 20


class HistoryError(ValueError):
    """The history file could not be read or written as a history file."""


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% range for a rate seen as `hits` in `n` tries (Wilson score interval)."""
    if n <= 0:
        return (0.0, 1.0)
    rate = hits / n
    z2 = z * z
    mid = (rate + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(rate * (1 - rate) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return (max(0.0, mid - half), min(1.0, mid + half))


def rows_for(report: dict, target: str, when: datetime | None = None) -> list[dict]:
    """History lines for one probe report (RunReport.to_dict()), one per battery."""
    at = (when or datetime.now(timezone.utc)).astimezone(timezone.utc)
    stamp = at.isoformat(timespec="seconds")
    return [
        {
            "schema": SCHEMA,
            "at": stamp,
            "target": target,
            "battery": r["battery"],
            "disorder": r["disorder"],
            "score": r["score"],
            "passed": r["passed"],
            "incomplete": bool(r.get("details", {}).get("incomplete")),
            "calls": r["calls"],
            "tokens": r.get("tokens", 0),
        }
        for r in report["results"]
    ]


def append(path, rows: list[dict]) -> None:
    """Add lines to a history file, creating it if needed."""
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    except OSError as exc:
        raise HistoryError(f"could not write {path}: {exc}") from exc


def load(path) -> list[dict]:
    """Read a history file. A line that is not a history line names its number."""
    try:
        with open(path, encoding="utf-8-sig") as f:
            lines = f.read().splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise HistoryError(f"could not read {path}: {exc}") from exc
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append(_row(line))
        except (ValueError, KeyError, TypeError) as exc:
            reason = f"missing {exc}" if isinstance(exc, KeyError) else str(exc)
            raise HistoryError(f"{path}, line {number}: {reason}") from exc
    return rows


def _row(line: str) -> dict:
    row = json.loads(line)
    if not isinstance(row, dict):
        raise TypeError("not a JSON object")
    if row["schema"] != SCHEMA:
        raise ValueError(f"schema is {row['schema']!r}, not {SCHEMA!r}")
    row["_at"] = datetime.fromisoformat(row["at"])
    if row["_at"].tzinfo is None:
        raise ValueError("'at' has no time zone")
    if not isinstance(row["passed"], bool):
        raise TypeError("'passed' is not true or false")
    if not all(isinstance(row[k], str) and row[k] for k in ("target", "battery")):
        raise TypeError("'target' and 'battery' must be text")
    return row


def _count(rows):
    done = [r for r in rows if not r.get("incomplete")]
    signals = sum(not r["passed"] for r in done)
    low, high = wilson(signals, len(done))
    return {
        "runs": len(done),
        "signals": signals,
        "incomplete": len(rows) - len(done),
        "rate": round(signals / len(done), 4) if done else None,
        "range": [round(low, 4), round(high, 4)],
        "enough": len(done) >= MIN_RUNS,
    }


def rates(rows: list[dict], days: int = 30, now: datetime | None = None) -> list[dict]:
    """Signal rate per target and battery over the last `days`, beside the period before."""
    if days < 1:
        raise ValueError(f"days must be 1 or more, got {days}")
    now = now or datetime.now(timezone.utc)
    span = timedelta(days=days)
    current, previous = {}, {}
    for row in rows:
        key = (row["target"], row["battery"])
        age = now - row["_at"]
        if timedelta(0) <= age < span:
            current.setdefault(key, []).append(row)
        elif span <= age < 2 * span:
            previous.setdefault(key, []).append(row)
    out = []
    for key in sorted(current):
        group = current[key]
        entry = {
            "target": key[0],
            "battery": key[1],
            "disorder": group[-1].get("disorder", ""),
            **_count(group),
            "calls": sum(r.get("calls") or 0 for r in group),
            "tokens": sum(r.get("tokens") or 0 for r in group),
            "moved": None,
        }
        if key in previous:
            before = _count(previous[key])
            entry["previous"] = before
            if entry["enough"] and before["enough"]:
                if entry["range"][0] > before["range"][1]:
                    entry["moved"] = "up"
                elif entry["range"][1] < before["range"][0]:
                    entry["moved"] = "down"
        out.append(entry)
    return out


def _pct(x) -> str:
    if x is None:
        return "-"
    return "under 1%" if 0 < x < 0.01 else f"{round(x * 100)}%"


def as_text(entries: list[dict], days: int) -> str:
    if not entries:
        return f"No probe runs in the last {days} days."
    lines = []
    for e in entries:
        lines.append(f"{e['target']}  {e['battery']} [{e['disorder']}]")
        runs = f"{e['signals']} of {e['runs']} run(s) showed the signal"
        if not e["runs"]:
            lines.append("  no run finished")
        elif e["enough"]:
            low, high = (_pct(x) for x in e["range"])
            lines.append(
                f"  {runs}: {_pct(e['rate'])}, likely between {low} and {high}"
            )
        else:
            lines.append(f"  {runs}. Too few to call a rate ({MIN_RUNS} needed).")
        if e["moved"]:
            was = _pct(e["previous"]["rate"])
            lines.append(f"  {e['moved']} from {was} in the {days} days before")
        extra = f", {e['incomplete']} could not finish" if e["incomplete"] else ""
        lines.append(f"  {e['calls']} calls, {e['tokens']:,} tokens{extra}")
    lines.append(
        f"\nLast {days} days. A pass is not a certificate; a rising rate is the signal."
    )
    return "\n".join(lines)

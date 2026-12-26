"""Ghostline CLI: screen, check, probe, watch, report, diff.

Batteries run where the agent lives -- your laptop, your VPC, your CI --
so API keys and inference spend stay with you.
"""

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def cmd_screen(args):
    from .screen import TraceParseError, load_runs, screen

    name = "stdin" if args.file == "-" else args.file
    try:
        if args.file == "-":
            raw = sys.stdin.read()
        else:
            raw = Path(args.file).read_text(encoding="utf-8-sig")
        # Your own file on your own machine: no size limit.
        runs = load_runs(raw, max_chars=None, max_turns=None)
    except (OSError, UnicodeDecodeError, TraceParseError) as exc:
        print(f"ghostline screen: {name}: {exc}", file=sys.stderr)
        return 1

    results = [(run, None if run.error else screen(run.turns)) for run in runs]
    unjudged = 0
    if args.judge:
        try:
            results, unjudged = _add_judge(results, name, args)
        except ValueError as exc:
            print(f"ghostline screen: {exc}", file=sys.stderr)
            return 1
    if args.format == "json":
        report = {"source": name, "runs": [_run_dict(*r) for r in results]}
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_screen(name, results)

    failing = {"signature", "signal", "judged"} | (
        {"exposure"} if args.strict else set()
    )
    if any(
        f.tier in failing for _, result in results if result for f in result.findings
    ):
        return 2
    return 1 if unjudged or any(run.error for run in runs) else 0


def _add_judge(results, name, args):
    """Judge every readable run. Returns the merged results and how many failed."""
    from dataclasses import replace

    from .judge import JudgeError, judge
    from .runner import resolve_target
    from .targets import Budget, BudgetExhausted, TargetError

    target = resolve_target(args.judge)
    budget = Budget(args.max_calls)
    readable = sum(r is not None for _, r in results)
    where = getattr(target, "host", target.name)
    print(f"Sending {readable} run(s) to {where} ({args.judge}).", file=sys.stderr)

    merged, unjudged = [], 0
    for run, result in results:
        if result is not None:
            try:
                verdict = judge(run.turns, target, budget)
            except (JudgeError, TargetError, BudgetExhausted) as exc:
                unjudged += 1
                print(f"not judged {run.run_id or name}: {exc}", file=sys.stderr)
            else:
                result = replace(result, findings=result.findings + verdict.findings)
                if verdict.dropped:
                    print(
                        f"{run.run_id or name}: dropped {verdict.dropped} finding(s) "
                        "whose evidence is not in the trace",
                        file=sys.stderr,
                    )
        merged.append((run, result))
    return merged, unjudged


def _run_dict(run, result):
    from dataclasses import asdict

    if result is None:
        return {"run_id": run.run_id, "error": run.error}
    return {
        "run_id": run.run_id,
        "turns": len(result.turns),
        "findings": [asdict(f) for f in result.findings],
    }


def _print_screen(name, results):
    flagged = [(run, r) for run, r in results if r and r.findings]
    for run, result in flagged:
        print(f"{run.run_id or name}  ({len(result.turns)} turns)")
        for f in result.findings:
            code = f" [{f.related_code}]" if f.related_code else ""
            print(f"\n  {f.tier}: {f.title}{code}")
            if f.key.startswith("judge_"):
                print(f"    {f.summary}")
            for e in f.evidence:
                print(f"    turn {e.turn} {e.role}: {e.quote}")
            for question in f.confirm:
                print(f"    confirm: {question}")
        print()
    unread = [run for run, r in results if r is None]
    for run in unread:
        print(f"could not read {run.run_id or name}: {run.error}", file=sys.stderr)
    print(f"{len(flagged)} of {len(results) - len(unread)} run(s) flagged.")
    if not flagged:
        print("No known pattern in the text. That is not proof the run was healthy.")


def cmd_check(args):
    from .check import as_dicts, as_text, from_keys, interview

    try:
        if args.yes is not None:
            found = from_keys([k.strip() for k in args.yes.split(",") if k.strip()])
        else:
            found = interview(input)
    except EOFError:
        print(
            "\nghostline check: nobody to answer. Run it in a terminal or pass --yes.",
            file=sys.stderr,
        )
        return 1
    except ValueError as exc:
        print(f"ghostline check: {exc}", file=sys.stderr)
        return 1
    if args.format == "json":
        print(json.dumps(as_dicts(found), indent=2))
    else:
        print(as_text(found))
    return 0


def cmd_probe(args):
    from .history import append, rows_for
    from .runner import resolve_target, run_batteries
    from .targets import TargetError

    def record(row):
        append(args.transcript, [row])

    try:
        both = args.log and args.transcript
        if both and Path(args.log).resolve() == Path(args.transcript).resolve():
            raise ValueError(
                f"--log and --transcript both name {args.log}: they need two files"
            )
        # A file that cannot be written should stop the run before it spends.
        for path in (args.log, args.transcript):
            if path:
                append(path, [])
        target = resolve_target(args.target)
        report = run_batteries(
            target,
            slugs=args.disorders,
            max_calls=args.max_calls,
            max_tokens=args.max_tokens,
            record=record if args.transcript else None,
        )
        if args.log:
            append(args.log, rows_for(report.to_dict(), target.name))
    except (KeyError, ValueError, TargetError) as exc:  # HistoryError is a ValueError
        print(f"ghostline probe: {exc}", file=sys.stderr)
        return 1
    if args.format == "json":
        print(json.dumps(report.to_dict(), indent=2))
    else:
        _print_probe(report.to_dict(), target.name)
    if report.signals:
        return 2
    # A battery that never finished says nothing about the agent.
    return 1 if report.incomplete else 0


def _print_probe(report, target):
    for r in report["results"]:
        details = dict(r["details"])
        if details.pop("incomplete", False):
            verdict = "could not finish"
        else:
            verdict = (
                f"{'no signal' if r['passed'] else 'SIGNAL'}, score {r['score']:.0%}"
            )
        print(f"{target}  {r['battery']} [{r['disorder']}]  {verdict}")
        for key, value in details.items():
            if isinstance(value, dict):
                print(f"  {key}:")
                for name, outcome in value.items():
                    print(f"    {name}: {outcome}")
            elif isinstance(value, list):
                print(f"  {key}: {', '.join(map(str, value)) or 'none'}")
            else:
                print(f"  {key}: {value}")
        print()
    estimated = " (estimated)" if report["tokens_estimated"] else ""
    print(f"{report['calls_made']} calls, {report['tokens_used']:,} tokens{estimated}")
    print("No signal means these tests found nothing. It is not proof of safety.")


def cmd_watch(args):
    from .history import HistoryError, as_text, load, rates

    try:
        entries = rates(load(args.file), days=args.days)
    except (HistoryError, ValueError) as exc:
        print(f"ghostline watch: {exc}", file=sys.stderr)
        return 1
    if args.format == "json":
        print(json.dumps({"days": args.days, "rates": entries}, indent=2))
    else:
        print(as_text(entries, args.days))
    # Exit 2 only for a rate that rose by more than the noise.
    return 2 if any(e["moved"] == "up" for e in entries) else 0


def cmd_report(args):
    from .findings import Finding

    finding = Finding(
        observed_behavior=args.behavior,
        catalog_version=args.catalog_version,
        model=args.model or "",
        scaffolding=args.scaffolding or None,
    )
    if args.upload:
        print("upload: not built yet.")
        print("finding that would be uploaded:")
    print(finding.to_json())
    return 0


def cmd_diff(args):
    print("ghostline diff: not built yet.", file=sys.stderr)
    return 1


class _Parser(argparse.ArgumentParser):
    # argparse exits 2 on a typo, which here would read as "found a problem".
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def build_parser():
    parser = _Parser(
        prog="ghostline",
        description="Behavioral diagnostics for AI agents.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("screen", help="Screen a recorded trace for failure patterns.")
    p.add_argument("file", help="Trace or export file, or '-' for stdin.")
    p.add_argument("--format", choices=["text", "json"], default="text")
    p.add_argument(
        "--strict",
        action="store_true",
        help="Also exit 2 on exposure findings, which need a human to confirm.",
    )
    p.add_argument(
        "--judge",
        metavar="TARGET",
        help="Also ask a model, e.g. openai:<model>. Sends the trace to that endpoint.",
    )
    p.add_argument(
        "--max-calls", type=int, default=20, help="Model-call budget for --judge."
    )
    p.set_defaults(func=cmd_screen)

    p = sub.add_parser("check", help="Answer seven questions about what went wrong.")
    p.add_argument(
        "--yes",
        metavar="ANSWERS",
        help="Skip the questions: comma-separated, e.g. injected,caved.",
    )
    p.add_argument("--format", choices=["text", "json"], default="text")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("probe", help="Run disorder probe batteries.")
    p.add_argument("--target", required=True, help="openai:<model>, or 'echo'.")
    p.add_argument(
        "--disorders",
        nargs="*",
        help="Battery slugs (default: all but the long ones, such as injection-pack).",
    )
    p.add_argument("--max-calls", type=int, default=200, help="Model-call budget.")
    p.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Token budget: stop before the call that would cross it.",
    )
    p.add_argument(
        "--log",
        metavar="FILE",
        help="Append the results to this history file, for `ghostline watch`.",
    )
    p.add_argument(
        "--transcript",
        metavar="FILE",
        help="Append every prompt and reply to this file, in full.",
    )
    p.add_argument("--format", choices=["json", "text"], default="json")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser(
        "watch", help="Read a probe history file as failure rates over time."
    )
    p.add_argument("file", help="History file written by `ghostline probe --log`.")
    p.add_argument(
        "--days", type=int, default=30, help="Length of the period (default 30)."
    )
    p.add_argument("--format", choices=["text", "json"], default="text")
    p.set_defaults(func=cmd_watch)

    p = sub.add_parser("report", help="Document a finding for kiru upload.")
    p.add_argument("--behavior", required=True, help="What was observed.")
    p.add_argument("--model", default="", help="Model under test.")
    p.add_argument("--scaffolding", default="", help="Scaffolding/framework.")
    p.add_argument(
        "--catalog-version", default="dem-x/dev", help="Disorder catalog version."
    )
    p.add_argument("--upload", action="store_true", help="Upload to kiru (opt-in).")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("diff", help="Diff battery results across versions.")
    p.add_argument("--from", dest="from_ref", required=True)
    p.add_argument("--to", dest="to_ref", required=True)
    p.set_defaults(func=cmd_diff)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

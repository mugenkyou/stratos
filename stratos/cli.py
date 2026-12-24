"""The ``stratos`` command."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from stratos import __version__


def _progress(done: int, total: int, episode: Dict[str, Any]) -> None:
    note = "" if episode["status"] == "completed" else f"  {episode['status']}: {episode['error'] or ''}"
    end = "\n" if note or not sys.stderr.isatty() and done == total else "\r"
    if note or sys.stderr.isatty() or done == total:
        print(f"{done}/{total} {episode['episode_id']}{note}", end=end, file=sys.stderr, flush=True)


def _report(stored) -> None:
    from stratos.api import table
    print(table(stored))
    print(f"{stored.meta['status']}: {stored.path}")


def _run(args) -> int:
    from stratos.runner import Manifest, run
    manifest = Manifest.load(args.manifest)
    if args.workers:
        manifest.runtime.workers = args.workers
    stored = run(manifest, args.out, resume=args.resume, progress=_progress, run_id=args.run_id)
    _report(stored)
    return 0 if stored.meta["status"] == "completed" else 3


def _compare(args) -> int:
    from stratos.api import compare
    _report(compare(args.controllers, args.radiation, args.episodes, args.seed, args.max_steps,
                    args.preset, args.workers or 1, args.out, _progress))
    return 0


def _bench(args) -> int:
    from stratos.api import parse_controller
    from stratos.bench import report, run_suite
    summary = run_suite(args.suite, [parse_controller(c) for c in args.controllers], args.out,
                        workers=args.workers or 1, episodes=args.episodes, progress=_progress)
    print(report(summary))
    if not summary["complete"]:
        print("Trial run: not a complete benchmark result.")
    return 0


def _verify(args) -> int:
    from stratos.runner import verify_results
    from stratos.store import Run
    changed = verify_results(Run.load(args.run))
    print("results.json matches the logs" if not changed else f"DIFFERENT: {', '.join(changed)}")
    return 1 if changed else 0


def _submit(args) -> int:
    from stratos.leaderboard import dump_entry, make_submission
    entry = make_submission(args.directory, args.controller, args.name or args.controller, args.author,
                            description=args.description, code=args.code, paper=args.paper, logs=args.logs)
    path = args.out or Path(f"{args.controller}.yaml")
    if path.exists():
        raise ValueError(f"{path} exists already")
    path.write_text(dump_entry(entry), encoding="utf-8")
    print(f"{path}\nNothing was uploaded. To submit, add this file to leaderboard/ in a pull request.")
    return 0


def _leaderboard(args) -> int:
    from stratos.leaderboard import board, load_entry, score
    if not args.check:
        print(board(args.directory, args.track))
        return 0
    entry = load_entry(args.check)
    if not args.logs:
        print("The file is valid. Add --logs DIR to recompute it from its logs.")
        return 0
    problems = score(entry, args.logs, args.episodes)
    print("\n".join(problems) if problems else "The results follow from the logs, and the simulator reproduces them.")
    return int(bool(problems))


def _export(args) -> int:
    from stratos.store import Run
    for path in Run.load(args.run).export_csv(args.out, audit=args.audit):
        print(path)
    return 0


def _controllers(args) -> int:
    from stratos.controllers import available_controllers
    from stratos.plugins import load_plugins
    load_plugins()
    print("\n".join(available_controllers()))
    return 0


def _plugins(args) -> int:
    from stratos.plugins import load_plugins
    found = load_plugins()
    for name, entry in found.items():
        print(f"{name}  {entry['version']}  {entry['status']}" + (f": {entry['error']}" if entry["error"] else ""))
    if not found:
        print("no plugins installed")
    return int(any(e["status"] == "failed" for e in found.values()))


def _serve(args) -> int:
    try:
        from stratos.server.dashboard import main
    except ImportError:
        print('stratos: the server needs: pip install "stratos-fdir[lab]"', file=sys.stderr)
        return 2
    main(args.rest)
    return 0


def _paper(args) -> int:
    from stratos.paper.__main__ import main as run_paper
    run_paper(args.rest)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stratos", description="Satellite fault recovery experiments")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, handler, help):
        p = commands.add_parser(name, help=help)
        p.set_defaults(handler=handler)
        p.add_argument("--plugin", action="append", default=[], metavar="FILE",
                       help="Python file with @register_* extensions; it runs with your permissions")
        return p

    p = add("run", _run, "run a manifest file")
    p.add_argument("manifest", type=Path)
    p.add_argument("--resume", type=Path, help="continue this run directory")
    p.add_argument("--run-id", help="name of the new run directory")
    p.add_argument("--workers", type=int)
    p.add_argument("--out", default="runs")

    p = add("compare", _compare, "compare controllers on the same faults")
    p.add_argument("controllers", nargs="+", metavar="[ID=]NAME[:PATH]")
    p.add_argument("--radiation", default="medium")
    p.add_argument("--preset", default="default_v1")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0, help="first seed")
    p.add_argument("--workers", type=int)
    p.add_argument("--out", default="runs")

    p = add("bench", _bench, "run a benchmark suite")
    p.add_argument("controllers", nargs="+", metavar="[ID=]NAME[:PATH]")
    p.add_argument("--suite", default="stratos-bench-1.0")
    p.add_argument("--episodes", type=int, help="fewer seeds per cell, for a trial run")
    p.add_argument("--workers", type=int)
    p.add_argument("--out", default="runs/bench", help="run the same command again to continue")

    p = add("verify", _verify, "recompute a run's results from its logs")
    p.add_argument("run", type=Path)

    p = add("submit", _submit, "write a leaderboard entry from a finished benchmark")
    p.add_argument("directory", type=Path, help="the --out directory of `stratos bench`")
    p.add_argument("controller")
    p.add_argument("--author", action="append", required=True, help="repeat for more authors")
    p.add_argument("--name")
    p.add_argument("--description", default="")
    p.add_argument("--code")
    p.add_argument("--paper")
    p.add_argument("--logs", help="public link to the logs")
    p.add_argument("--out", type=Path)

    p = add("leaderboard", _leaderboard, "show the leaderboard or check an entry")
    p.add_argument("directory", type=Path, nargs="?", default=Path("leaderboard"))
    p.add_argument("--track", default="hard")
    p.add_argument("--check", type=Path, metavar="FILE")
    p.add_argument("--logs", type=Path, help="with --check: the submitted benchmark directory")
    p.add_argument("--episodes", type=int, help="with --logs: episodes per track to simulate again")

    p = add("export", _export, "write a run's logs as CSV")
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--audit", action="store_true", help="include the hidden truth")

    add("controllers", _controllers, "list controllers")
    add("plugins", _plugins, "list installed plugins and whether they loaded")
    p = add("paper", _paper, "train or evaluate the paper protocol")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p = add("serve", _serve, "start STRATOS Lab and the live view; see `stratos serve -- --help`")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["paper"]:
        try:
            return _paper(argparse.Namespace(rest=argv[1:]))
        except (ValueError, OSError, ImportError) as exc:
            print(f"stratos paper: {exc}", file=sys.stderr)
            return 2
    if argv[:1] == ["serve"]:    # its options belong to the dashboard's own parser
        return _serve(argparse.Namespace(rest=[a for a in argv[1:] if a != "--"]))
    args = build_parser().parse_args(argv)
    from stratos.contracts import ContractError
    from stratos.store import StoreError
    try:
        for path in args.plugin:
            from stratos.plugins import add_plugin_file
            add_plugin_file(path)
        return args.handler(args)
    except (ValueError, OSError, ContractError, StoreError) as exc:
        print(f"stratos: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

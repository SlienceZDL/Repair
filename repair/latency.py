"""Run only the requested container placements and compare both ends of real synthesis jobs."""

import argparse
import re

from . import survey_run as runner
from .latency_data import HASHES, PROTOCOL, release
from .latency_report import report
from .plan import BASE, SIZES, require
from .survey_data import REPEATS, buffer, codes, read_csv
from .targets import GROUPS


def root_for(session):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", session), "session name")
    path = BASE / "runs" / ("latency-" + session)
    require(path.resolve() == path, "unexpected output path")
    return path


def selection(args):
    items, _, _, pilot = release()
    permitted = set(items)
    if args.ids:
        permitted = set(args.ids)
        require(permitted <= set(items), "unknown candidate ID")
    elif args.tier == "pilot":
        permitted = pilot
    elif args.tier == "controls":
        from .latency_data import ANCHORS, CONTROLS

        permitted = set(ANCHORS + CONTROLS)
    groups = set(args.groups)
    if args.ids:
        require(all(items[i]["group"] in groups for i in args.ids), "ID outside requested groups")
    active = [v for k, v in items.items() if k in permitted and v["group"] in groups]
    require(
        active and len(set(args.groups)) == len(args.groups) and args.limit >= 0,
        "empty selection or negative limit",
    )
    placements = set(args.placements)
    require(
        len(placements) == len(args.placements)
        and all(any(p in codes(r["group"], True) for r in active) for p in placements),
        "incompatible placement",
    )
    require(
        all(placements.intersection(codes(r["group"], True)) for r in active), "missing placement"
    )
    args.both = True
    args.available = "".join(sorted(set("".join(placements))))
    args.family = "all"
    return items, runner.digest(HASHES), active, placements


def plan(args, selected):
    _, _, active, placements = selected
    print(f"Fixed MiB {args.fixed_mib}" if args.fixed_mib else "Full size sweep")
    total = 0
    for group in args.groups:
        selected = [r for r in active if r["group"] == group]
        if not selected:
            continue
        count = len(selected) * len(placements.intersection(codes(group, True)))
        total += count
        print(group, "buffer MiB", buffer(group, args.buffers), "XML x placement", count)
        for r in selected:
            print(
                r["id"],
                r["name"],
                "chunks",
                r["chunks"],
                "channels",
                r["channels"],
                "max_tbs",
                r["max_tbs"],
            )
    print(total * (1 + REPEATS), "launches from scratch")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd", required=True)
    for k in ("plan", "run", "report", "recover", "show"):
        p = sub.add_parser(k)
        if k != "plan":
            p.add_argument("--session", required=True)
        if k in ("run", "plan"):
            p.add_argument("--groups", nargs="+", choices=GROUPS, default=["ag-2x8", "ar-2x8"])
            p.add_argument(
                "--placements",
                nargs="+",
                required=True,
                help="Only approved ordered groups, e.g. 23",
            )
            p.add_argument("--buffers", choices=["cap", "4", "16"], default="cap")
            p.add_argument(
                "--fixed-mib",
                type=int,
                choices=SIZES,
                help="Use a fresh session for each fixed size",
            )
            p.add_argument("--tier", choices=["pilot", "full", "controls"], default="pilot")
            p.add_argument("--ids", nargs="+", help="Explicit XMLs take precedence over tier")
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--retry-failed", action="store_true")
    args = cli.parse_args()
    if args.cmd == "plan":
        return plan(args, selection(args))
    root = root_for(args.session)
    items, _, _, _ = release()
    if args.cmd == "recover":
        return runner.recover(root, items=items)
    if args.cmd == "run":
        cfg, data = runner.run(root, args, latency=selection(args))
    else:
        (cfg,) = read_csv(root / "config.csv")
        require(
            cfg["session"] == root.name
            and cfg["protocol"] == PROTOCOL
            and cfg["index"] == runner.digest(HASHES),
            "different session or catalog",
        )
        data = runner.journal(root, cfg, items=items)
    report(root, cfg, data)
    if args.cmd == "show" and data:
        print((root / "report.md").read_text())
        for p in ["points.csv", "winners.csv"]:
            if (root / p).exists():
                print((root / p).read_text(), end="")


if __name__ == "__main__":
    main()

"""Run the complete A100 XML survey, or print validated CSV pages for manual transcription."""

import argparse
import re
import sys
from collections import Counter

from . import survey_run as runner
from .nic_catalog import digest
from .plan import BASE, SIZES, require
from .survey_data import (
    CATSHA,
    PROTOCOL,
    REPEATS,
    buffer,
    catalog,
    codes,
    excluded,
    read_csv,
    verify,
)
from .survey_report import report
from .targets import GROUPS, decimal

FAMILIES = ("all", "syccl", "vericcl", "focus")
PAGE = 40
COLUMNS = "placement,id,status," + ",".join(f"m{m}" for m in SIZES)


def plan(args):
    rows = verify(deep=True)
    print("group buffer_MiB S_run V_run S_skip V_skip placements XML_placements mpirun")
    total = 0
    for g in GROUPS:
        counts = Counter((r["id"][0], bool(excluded(r))) for r in rows if r["group"] == g)
        n = len(codes(g, args.both))
        tasks = n * (counts["S", False] + counts["V", False])
        print(
            g,
            buffer(g, args.buffers),
            *(counts[f, x] for x in [False, True] for f in "SV"),
            n,
            tasks,
            tasks * (REPEATS + 1),
        )
        total += tasks
    print(
        total,
        "eligible XML placements,",
        total * len(SIZES),
        "points,",
        total * (REPEATS + 1),
        "benchmark launches",
    )
    for r in rows:
        if excluded(r):
            print("SKIP", r["id"], r["name"], excluded(r))


def path(session):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", session), "session name")
    root = BASE / "runs" / ("survey-" + session)
    require(root.resolve() == root, "unexpected path")
    return root


def selection(group, both, family, placement):
    require(group in GROUPS and family in FAMILIES, "report selection")
    orders = codes(group, both)
    require(placement == "all" or placement in orders, "unknown placement")
    return [
        (c, i)
        for c in orders
        if placement in ("all", c)
        for i, item in catalog().items()
        if item["group"] == group and runner.includes(item, family)
    ]


def pages(cfg, compact, g, family, placement):
    idx = {(r["placement"], r["id"]): r for r in compact}
    rows = []
    for key in selection(g, cfg["orders"] == "both", family, placement):
        r = idx[key]
        rows.append(",".join(str(r[c]) for c in COLUMNS.split(",")))
    snapshot = digest("\n".join(rows).encode())[:16]
    for start in range(0, len(rows), PAGE):
        header = ",".join(
            [
                PROTOCOL,
                cfg["session"],
                cfg["kit"][:12],
                CATSHA[:12],
                cfg["buffers"],
                cfg["orders"],
                g,
                family,
                placement,
                snapshot,
                str(start // PAGE + 1),
                str((len(rows) + PAGE - 1) // PAGE),
            ]
        )
        block = "\n".join([header, COLUMNS, *rows[start : start + PAGE]])
        yield block + "\nEND," + digest(block.encode())[:20]


def validate_pages(text):
    """Accept reordered blocks, detect holes, changes, stale IDs and conflicting measurements."""
    pages_by_section = {}
    records = {}
    session = None
    lines = iter(l.strip() for l in text.splitlines() if l.strip())
    for header in lines:
        version, name, kit, idx, profile, mode, g, family, placement, snapshot, num, count = (
            header.split(",")
        )
        session = session or (name, kit, profile, mode)
        require(
            session == (name, kit, profile, mode)
            and idx == CATSHA[:12]
            and version == PROTOCOL
            and mode in ("both", "once")
            and profile in ("4", "16", "cap"),
            "mixed versions or sessions",
        )
        keys = selection(g, mode == "both", family, placement)
        start = (int(num) - 1) * PAGE
        require(
            int(count) == (len(keys) + PAGE - 1) // PAGE and 0 <= start < len(keys), "page number"
        )
        parts = pages_by_section.setdefault((g, family, placement), (snapshot, int(count), {}))
        require(parts[0] == snapshot and int(num) not in parts[2], "duplicate or mixed snapshots")
        require(next(lines, "") == COLUMNS, "columns")
        payload = []
        for key in keys[start : start + PAGE]:
            row = next(lines, "")
            code, ident, state, *samples = row.split(",")
            require(key == (code, ident) and len(samples) == len(SIZES), "missing row or size")
            reason = excluded(catalog()[ident])
            require(
                state == "SKIP_" + reason
                if reason
                else re.fullmatch(r"OK|PENDING|PARTIAL_[0-4]|ERROR_[A-Z0-9_-]+", state),
                "invalid status",
            )
            if state == "OK":
                for cell in samples:
                    peak, med = cell.split("/")
                    require(decimal(peak) >= decimal(med), "invalid peak or median")
            elif state.startswith(("PARTIAL_", "ERROR_")) and any(samples):
                require(
                    all(x.endswith("/") and decimal(x[:-1]) for x in samples), "incomplete peak"
                )
            else:
                require(not any(samples), "unexpected measurement")
            require(records.setdefault(key, row) == row, "conflicting results")
            payload.append(row)
        block = "\n".join([header, COLUMNS, *payload])
        require(next(lines, "") == "END," + digest(block.encode())[:20], "transcription checksum")
        parts[2][int(num)] = payload
    require(records, "no pages")
    for section, (snapshot, count, parts) in pages_by_section.items():
        missing = sorted(set(range(1, count + 1)) - parts.keys())
        require(not missing, f"{section}: missing pages {missing}")
        rows = [l for n in sorted(parts) for l in parts[n]]
        require(digest("\n".join(rows).encode())[:16] == snapshot, "snapshot checksum")
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    show = sub.add_parser("plan")
    run = sub.add_parser("run")
    rep = sub.add_parser("report")
    send = sub.add_parser("show")
    recover = sub.add_parser("recover")
    sub.add_parser("verify")
    for cli in (run, show):
        cli.add_argument("--buffers", choices=["cap", "4", "16"], default="cap")
        cli.add_argument(
            "--both", action="store_true", help="include both rank orders of every pair"
        )
    for cli in (run, rep, send, recover):
        cli.add_argument("--session", required=True)
    for cli in (run, send):
        cli.add_argument("--family", default="all", choices=FAMILIES)
    send.add_argument("--group", choices=GROUPS, required=True)
    send.add_argument("--placement", default="all")
    send.add_argument("--page", type=int)
    run.add_argument(
        "--available", required=True, help="authorized host indices, e.g. 01, 23 or 0123"
    )
    run.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--retry-failed", action="store_true")
    args = p.parse_args()
    if args.action == "plan":
        return plan(args)
    if args.action == "verify":
        records = validate_pages(sys.stdin.read())
        print(
            len(records),
            "records checked,",
            sum(r.split(",")[2] == "OK" for r in records.values()),
            "complete",
        )
        return
    root = path(args.session)
    if args.action == "recover":
        return runner.recover(root)
    if args.action == "run":
        require(
            re.fullmatch("[0-3]{2,4}", args.available)
            and len(set(args.available)) == len(args.available)
            and args.limit >= 0
            and len(args.groups) == len(set(args.groups)),
            "host indices, groups or limit",
        )
        require(
            any(len(args.available) >= len(codes(g, args.both)[0]) for g in args.groups),
            "no authorized placement",
        )
        runner.run(root, args)
    with runner.exclusive():
        (cfg,) = read_csv(root / "config.csv")
        require(
            cfg["session"] == root.name
            and cfg["index"] == CATSHA
            and cfg["protocol"] == PROTOCOL
            and cfg["orders"] in ("once", "both")
            and cfg["repeats"] == str(REPEATS),
            "wrong session",
        )
        data = runner.journal(root, cfg)
        if args.action == "show":
            import contextlib

            with contextlib.redirect_stdout(sys.stderr):
                compact = report(root, cfg, data)
            blocks = list(pages(cfg, compact, args.group, args.family, args.placement))
            require(
                args.page is None or 1 <= args.page <= len(blocks),
                f"expected page 1..{len(blocks)}",
            )
            print(blocks[args.page - 1] if args.page else "\n".join(blocks))
        else:
            report(root, cfg, data)


if __name__ == "__main__":
    main()

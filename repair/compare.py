"""Recheck an approved manually copied bandwidth table on the local machine."""

import argparse
import csv
from pathlib import Path

from . import targets
from .plain import lines
from .plan import CASES, require
from .selection import assess_point


def compare(markdown, table):
    ref = targets.extract(markdown.read_text(encoding="utf-8-sig"))
    targets.verified(ref)
    require(table.name == "修复前后algbw.csv", "use the original bandwidth table name")
    rows = csv.reader(lines(table))
    next(rows)
    last, failures = {}, []
    print("group-size_MiB reference initial final deviation_pct status")
    for c, row in zip(CASES.values(), rows, strict=True):
        goal = targets.decimal(ref[c.name])
        values, _, _, issues = assess_point(row[2], row[3], goal, last.get(c.group))
        last[c.group] = values
        if issues:
            failures.append(c.name)
        print(
            c.name, goal, *values, f"{(values[1] - goal) * 100 / goal:+.4f}", ",".join(issues) or "PASS"
        )
    print("Failed rows", len(failures), "of", len(CASES))
    return not failures


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("markdown", type=Path)
    p.add_argument("table", type=Path)
    args = p.parse_args()
    if not compare(args.markdown, args.table):
        raise SystemExit(2)

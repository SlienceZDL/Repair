"""Page an approved table on a terminal or check its normalized plaintext hash locally."""

import argparse
import csv
import hashlib
import math
import re
import sys
from pathlib import Path

from .bench import HEADER
from .plan import CASES, M, require
from .plot import load


def lines(path):
    require(not path.is_symlink() and path.is_file(), "regular CSV required")
    if path.name in ("修复前后algbw.csv", "配对algbw.csv"):
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        require(len(rows) == 25 and rows[0] == HEADER, "expected complete bandwidth table")
        for row, c in zip(rows[1:], CASES.values(), strict=True):
            require(
                len(row) == 5
                and row[:2] == [c.group, str(c.mib * M)]
                and all(math.isfinite(float(x)) and float(x) > 0 for x in row[2:]),
                "invalid timing row",
            )
            require(row[4].strip() == f"{float(row[3]) / float(row[2]):.2f}", "invalid ratio")
    else:
        load(path)
    data = path.read_text(encoding="utf-8-sig").splitlines()
    # Terminal copy can lose trailing spaces or change CRLF to LF.
    data = [x.rstrip() for x in data]
    require(all(re.fullmatch(r"[A-Za-z0-9_(),./+\- ]+", row) for row in data), "non-table characters")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--page", type=int)
    p.add_argument("--rows", type=int, default=100)
    p.add_argument("--check")
    a = p.parse_args()
    require(1 <= a.rows <= 500, "1..500 rows")
    rows = lines(a.file)
    digest = hashlib.sha256(("\n".join(rows) + "\n").encode()).hexdigest()
    count = math.ceil(len(rows) / a.rows)
    print(f"lines={len(rows)} pages={count} normalized_sha256={digest}", file=sys.stderr)
    if a.check:
        require(digest == a.check, "plaintext differs")
    if a.page is not None:
        require(sys.stdout.isatty() and 1 <= a.page <= count, "select a valid page on the terminal")
        first = (a.page - 1) * a.rows
        for row in rows[first : first + a.rows]:
            print(row)


if __name__ == "__main__":
    main()

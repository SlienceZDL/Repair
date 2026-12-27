"""Read the pinned VeriCCL column from the bundled A100 benchmark table."""

import argparse
import hashlib
import re
import sys
from decimal import Decimal
from pathlib import Path

from .plan import BASE, CASES, SIZES, read, require, write

GROUPS = tuple(dict.fromkeys(c.group for c in CASES.values()))
BUNDLED = Path(__file__).resolve().parents[1] / "references" / "A100-Algbw.md"
REFERENCE = BASE / "a100-reference.json"
DIGEST = "b55e083db2620a90cac1da568d5c7d355a5e50e2e44f1547e9b71cd6a844795a"
LIMIT_PCT = 5


def decimal(value):
    x = Decimal(str(value))
    require(x.is_finite() and x > 0, "expected finite positive GB/s")
    return x


def near(actual, target):
    goal = decimal(target)
    return abs(decimal(actual) - goal) * 100 <= LIMIT_PCT * goal


def canonical(data):
    require(set(data) == set(CASES), "expected all 24 points")
    lines = []
    for g in GROUPS:
        row = [decimal(data[f"{g}-{s}"]) for s in SIZES]
        require(all(x < y for x, y in zip(row, row[1:], strict=False)), "check size order")
        require(all(x == x.quantize(Decimal("0.01")) for x in row), "unexpected reference precision")
        lines.append(g + " " + " ".join(format(x, ".2f") for x in row))
    return "\n".join(lines) + "\n"


def verified(data):
    text = canonical(data)
    require(hashlib.sha256(text.encode()).hexdigest() == DIGEST, "wrong A100-Algbw.md VeriCCL column")
    return text


def extract(markdown, column="VeriCCL algbw"):
    data, seen = {}, set()
    group = header = None
    for original in markdown.splitlines():
        line = original.strip()
        if line.startswith("#"):
            section = re.fullmatch(r"##\s+(AllGather|AllReduce)\s*[—–-]\s*([24])[×x]8", line)
            group = header = None
            if section:
                op = "ag" if section[1] == "AllGather" else "ar"
                group = f"{op}-{section[2]}x8"
                require(group not in seen, "duplicate group")
                seen.add(group)
            continue
        if not group or not line.startswith("|"):
            continue
        cells = [s.strip() for s in line.strip("|").split("|")]
        if not header:
            require(cells[0] == "size" and cells.count(column) == 1, "wrong column")
            header = cells
            continue
        require(len(cells) == len(header), "table width")
        if all(re.fullmatch(r":?-{3,}:?", x) for x in cells):
            continue
        match = re.fullmatch(r"(\d+)\s*(MiB|GiB)", cells[0])
        require(match, "wrong size or unit")
        size = int(match[1]) * (1024 if match[2] == "GiB" else 1)
        key = f"{group}-{size}"
        require(key in CASES and key not in data, "bad or duplicate size")
        value = cells[header.index(column)]
        require(re.fullmatch(r"\d+\.\d{2}", value), "expected a decimal, not a speedup")
        data[key] = value
    if column == "VeriCCL algbw":
        canonical(data)
    else:
        require(set(data) == set(CASES), "expected all 24 reference points")
        for v in data.values():
            decimal(v)
    return data


def decode(text):
    data = {}
    for line in text.strip().splitlines():
        cells = line.split()
        require(len(cells) == 7 and cells[0] in GROUPS, "paste four rows, six values each")
        for size, v in zip(SIZES, cells[1:], strict=True):
            key = f"{cells[0]}-{size}"
            require(key not in data and re.fullmatch(r"\d+\.\d{2}", v), "bad or duplicate value")
            data[key] = v
    verified(data)
    return data


def load():
    require(BUNDLED.is_file(), f"missing repository reference: {BUNDLED}")
    data = extract(BUNDLED.read_text(encoding="utf-8-sig"))
    verified(data)
    if REFERENCE.exists():
        require(read(REFERENCE) == data, "installed reference differs from the repository table")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare").add_argument("markdown", type=Path)
    sub.add_parser("install")
    sub.add_parser("check")
    args = p.parse_args()
    if args.action == "prepare":
        text = verified(extract(args.markdown.read_text(encoding="utf-8-sig")))
        print(
            "source /root/repair-a100/Repair/env.sh && \"$PY\" -m repair.targets install <<'A100_INPUT'"
        )
        print(text, end="")
        print("A100_INPUT")
        return
    from .site import controller

    controller()
    source = load()
    if args.action == "install":
        data = decode(sys.stdin.read())
        require(source == data, "different installed reference")
        if not REFERENCE.exists():
            write(REFERENCE, data)
    print(len(source), "A100 reference points verified", DIGEST)


if __name__ == "__main__":
    main()

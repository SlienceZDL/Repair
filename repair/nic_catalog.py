"""Read immutable native XML and directed VeriCCL repair records."""

import argparse
import csv
import hashlib
import json
import math
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

from .nicxml import geometry
from .plan import CASES, PIN, require, sha
from .targets import GROUPS

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "xml" / "vericcl-pairs.zip"
LEDGER = ARCHIVE.with_name("pairs.csv")
PACK_SHA = "82551a7a48f409657b059218008d890fe0954304d70d1afea82472c89b4ee891"
INDEX_SHA = "f0967fc72169cbcc2ac4e6f318793a23970c18af5ec7747fb519288eea6848c2"
WEIGHTS = dict(path=50, routed_channel=20, instructions=10, chunks=10, channels=10)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def profile(replay, pool):
    """Intern paths within a group, keeping both rank-only and rank/channel comparisons."""

    def code(key):
        return pool.setdefault(key, len(pool))

    routes = [(code(tuple(d for d, _ in path)), code(path)) for path in replay.paths()]
    require(all(0 < len(key) for key in pool), "empty remote path")
    stride = replay.ranks * (replay.ranks - 1)
    require(len(routes) == replay.count * stride, "missing flow")
    return dict(
        chunks=replay.chunks,
        channels=replay.width,
        tokens=replay.tokens,
        rows=[routes[i : i + stride] for i in range(0, len(routes), stride)],
    )


def compare(left, right):
    """Exact matching on aligned byte intervals and the same ordered rank pair."""
    a, b = left["rows"], right["rows"]
    parts = math.lcm(len(a), len(b))
    total = parts * len(a[0])
    paths = lanes = 0
    for i in range(parts):
        lrow, rrow = a[i * len(a) // parts], b[i * len(b) // parts]
        for (p, c), (q, d) in zip(lrow, rrow, strict=True):
            paths += p == q
            lanes += c == d
    x, y = left["tokens"], right["tokens"]
    score = dict(
        path=paths / total,
        routed_channel=lanes / total,
        instructions=2 * (x & y).total() / (x.total() + y.total()),
    )
    for k in ("chunks", "channels"):
        score[k] = min(left[k], right[k]) / max(left[k], right[k])
    return dict(
        score=round(sum(WEIGHTS[k] * v for k, v in score.items()) / 100, 10),
        **{k: round(v, 10) for k, v in score.items()},
        flows=total,
        equal_paths=paths,
        equal_routed_channels=lanes,
    )


def key(initial, final):
    return initial + "|" + final


@lru_cache(maxsize=1)
def catalog():
    require(sha(ARCHIVE) == PACK_SHA and sha(LEDGER) == INDEX_SHA, "wrong VeriCCL release")
    with zipfile.ZipFile(ARCHIVE) as src:
        doc = json.loads(src.read("catalog.json"))
        expected = {"catalog.json", *(v["path"] for v in doc["items"].values())}
        require(
            len(src.namelist()) == len(expected) and set(src.namelist()) == expected,
            "archive members",
        )
    require(
        doc["source"] == PIN and doc["weights"] == WEIGHTS and doc["ledger"] == INDEX_SHA,
        "wrong source or ledger",
    )
    pairs = doc["pairs"]
    linked = set()
    for group in GROUPS:
        subset = {n for n, v in doc["items"].items() if v["group"] == group}
        require(subset == {f"vericcl-{group}-{i + 1}" for i in range(len(subset))}, "numbering")
        for n in subset:
            require(doc["items"][n]["path"] == f"{group}/{n}.xml", "invalid XML member")
    for k in pairs:
        a, b = k.split("|")
        require(
            a != b and doc["items"][a]["group"] == doc["items"][b]["group"] in GROUPS, "bad parent"
        )
        linked.update((a, b))
    require(linked == set(doc["items"]), "unpaired XML")
    return doc


@lru_cache(maxsize=10)
def original(name):
    item = catalog()["items"][name]
    with zipfile.ZipFile(ARCHIVE) as src:
        raw = src.read(item["path"])
    require(digest(raw) == item["sha256"], "changed XML " + name)
    return raw


def xml(name, case, buf):
    require(catalog()["items"][name]["group"] == case.group, "wrong operator or scale")
    raw = original(name)
    return raw, geometry(raw, case, buf)


def names(group):
    return sorted(
        [n for n, v in catalog()["items"].items() if v["group"] == group],
        key=lambda n: int(n.rsplit("-", 1)[1]),
    )


def prepared(target=None):
    """Check all six sizes and stage each distinct XML just once per session."""
    rows = {}
    for n, item in catalog()["items"].items():
        raw = original(n)
        for c in CASES.values():
            if c.group != item["group"]:
                continue
            for b in (c.cap, c.cap // 2, c.cap // 4):
                shape = geometry(raw, c, b)
                require(
                    all(shape[k] == item[k] for k in ("channels", "chunks")), "metadata mismatch"
                )
        rows[item["path"]] = item["sha256"]
        if target is not None:
            path = target / item["path"]
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".part")
                tmp.write_bytes(raw)
                tmp.replace(path)
            require(sha(path) == item["sha256"], "changed staged XML")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, help="new structural comparison CSV")
    args = p.parse_args()
    doc = catalog()
    prepared()
    with LEDGER.open() as f:
        records = list(csv.DictReader(f))
    for g in GROUPS:
        subset = names(g)
        print(
            g,
            len(subset),
            "XML",
            Counter(doc["items"][n]["channels"] for n in subset),
            "directed pairs",
            sum(k.split("|")[0] in subset for k in doc["pairs"]),
        )
        for c in CASES.values():
            if c.group == g:
                print(
                    c.name,
                    len({r["pair_id"] for r in records if r["case"] == c.name}),
                    "source pairs",
                )
    print(len(records), "solve records", len(doc["pairs"]), "unique directed pairs")
    if args.output:
        with args.output.open("x", newline="") as f:
            w = csv.writer(f)
            fields = ["score", *WEIGHTS, "flows", "equal_paths", "equal_routed_channels"]
            w.writerow(["pair_id", "initial", "final", "source_mib", *fields])
            for k, v in doc["pairs"].items():
                w.writerow(
                    [
                        v["pair_id"],
                        *k.split("|"),
                        "|".join(map(str, v["source_mib"])),
                        *(v[x] for x in fields),
                    ]
                )


if __name__ == "__main__":
    main()

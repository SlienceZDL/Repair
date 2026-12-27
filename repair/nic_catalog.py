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

from .nicxml import MAX_TBS, check_launch, geometry, thread_blocks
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
def historical():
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


RAIL_ARCHIVE = ARCHIVE.with_name("vericcl-rail.zip")
RAIL_LEDGER = LEDGER.with_name("rail-jobs.csv")
RAIL_SOURCE = "cf0b71fe1030f446d30e34c26f5f4e9adb9d5070"
RAIL_SHA = "fb648ab1caa05c721266ff7adde9c3a20ebce01145fe71a5a39e9ddea0854f75"
RAIL_INDEX = "7b91b0945b77742eb58bc95bfb6b82b57894b90849e7e9756c52252484efc163"


@lru_cache(maxsize=1)
def rail():
    require(
        sha(RAIL_ARCHIVE) == RAIL_SHA and sha(RAIL_LEDGER) == RAIL_INDEX, "changed rail release"
    )
    with zipfile.ZipFile(RAIL_ARCHIVE) as z:
        doc = json.loads(z.read("catalog.json"))
        entries = ["catalog.json", *(v["path"] for v in doc["items"].values())]
        require(sorted(entries) == sorted(z.namelist()), "unexpected rail archive entry")
    require(
        doc["source"] == RAIL_SOURCE and doc["limit"] == MAX_TBS and doc["ledger"] == RAIL_INDEX,
        "rail provenance",
    )
    for name, item in doc["items"].items():
        g = item["group"]
        require(
            g in GROUPS
            and name.startswith(f"vericcl-{g}-")
            and name.rsplit("-", 1)[1].isdigit()
            and item["path"] == f"{g}/{name}.xml"
            and item["max_tbs"] <= MAX_TBS,
            "rail name or TB limit",
        )
    return doc


@lru_cache(maxsize=1)
def rail_rows():
    doc = rail()
    with RAIL_LEDGER.open() as f:
        rows = tuple(csv.DictReader(f))
    seen, active = set(), set()
    for row in rows:
        c = CASES[row["case"]]
        require(row["job"] not in seen and row["checks"] == "valid/valid", "job or checks")
        seen.add(row["job"])
        for side in ("initial", "final"):
            item = doc["items"][row[side]]
            require(
                c.group == item["group"] and item["sha256"] == row[side + "_sha256"], "source XML"
            )
        if row["initial"] != row["final"]:
            k = key(row["initial"], row["final"])
            require(
                row["adopted"] == "1"
                and c.mib in doc["pairs"][k]["source_mib"]
                and float(row["initial_model_us"]) > float(row["final_model_us"]),
                "adoption",
            )
            active.add(k)
        else:
            require(row["adopted"] == "0", "unchanged incumbent")
    require({r["case"] for r in rows} == set(CASES) and active == set(doc["pairs"]), "coverage")
    return rows


@lru_cache(maxsize=1)
def excluded():
    bad = {}
    with zipfile.ZipFile(ARCHIVE) as src:
        for name, info in historical()["items"].items():
            peak = max(thread_blocks(src.read(info["path"]), CASES[info["group"] + "-64"]))
            if peak > MAX_TBS:
                bad[name] = peak
    return bad


@lru_cache(maxsize=1)
def catalog():
    """Only two different endpoints of an adopted repair can enter pair experiments."""
    old = historical()
    extra = rail()
    rail_rows()
    eligible = dict(old["items"])
    for n, item in extra["items"].items():
        require(n not in eligible or eligible[n]["sha256"] == item["sha256"], "name collision")
        eligible[n] = item
    pairs, used = {}, set()
    blocked = excluded()
    for source in (old, extra):
        for edge, info in source["pairs"].items():
            a, b = edge.split("|")
            if a in blocked or b in blocked:
                continue
            require(a != b and eligible[a]["group"] == eligible[b]["group"], "bad repair")
            used.update((a, b))
            if edge in pairs:
                prior = pairs[edge]
                require(info["score"] == prior["score"], "different path similarity")
                info = dict(prior, source_mib=sorted(set(prior["source_mib"] + info["source_mib"])))
            pairs[edge] = info
    return dict(
        old, items={n: eligible[n] for n in sorted(used)}, pairs=pairs, rail_source=RAIL_SOURCE
    )


@lru_cache(maxsize=12)
def rail_bytes(name):
    item = rail()["items"][name]
    with zipfile.ZipFile(RAIL_ARCHIVE) as z:
        raw = z.read(item["path"])
    require(digest(raw) == item["sha256"], "rail digest")
    return raw


@lru_cache(maxsize=10)
def original(name):
    item = catalog()["items"][name]
    if name in rail()["items"]:
        return rail_bytes(name)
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
        check_launch(raw, CASES[item["group"] + "-64"])
        for c in CASES.values():
            if c.group != item["group"]:
                continue
            for b in (4, 16):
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
        records = list(csv.DictReader(f)) + list(rail_rows())
    records = [r for r in records if key(r["initial"], r["final"]) in doc["pairs"]]
    print("Excluded above", MAX_TBS, "TB per rank", excluded())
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
                    len({key(r["initial"], r["final"]) for r in records if r["case"] == c.name}),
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

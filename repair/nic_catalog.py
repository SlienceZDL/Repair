"""Build and read an auditable, deterministic shortlist of NICusage schedules."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

from .nicxml import Replay, activate, geometry
from .plan import CASES, M, read, require, sha
from .targets import GROUPS

SOURCE = "e9b9785a09060e0abf8d19de02fb63d72bb70c7b"
INDEX_SHA = "15bde8eb8c380a314b040e7eff6890057be50f647c925bed46478ba6220f6a70"
ARCHIVE = Path(__file__).resolve().parents[1] / "references" / "nicusage.zip"
PACK_SHA = "610c463ca45cf4495b16967d3b67be94fae26afa093e2303cb6a68d0e1747e0d"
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


def key(a, b):
    return "|".join(sorted([a, b]))


def pack(source, target):
    require(os.getenv("REPAIR_ON_SITE") != "1", "pack only on the development machine")
    index = source / "xml/index.json"
    require(sha(index) == INDEX_SHA, "need pinned NICusage index")
    doc = dict(source=SOURCE, source_index=INDEX_SHA, weights=WEIGHTS, items={}, pairs={})
    with zipfile.ZipFile(target, "w") as out:

        def emit(name, raw):
            out.writestr(
                zipfile.ZipInfo(name),
                raw,
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )

        for group in GROUPS:
            case = CASES[group + "-2048"]
            candidates = read(index)[f"{case.nodes}x8-{case.op}"]["candidates"]
            profiles, pool = {}, {}
            for recipe, record in sorted(candidates.items()):
                name = Path(record["xml"]).stem
                raw = (source / record["xml"]).read_bytes()
                shape = geometry(activate(raw, case), case, case.cap)
                require(
                    record["verify"]
                    and set(record["symbolic"].values()) == {"valid"}
                    and record["sha256"] == digest(raw)
                    and name.startswith("vericcl-" + group + "-")
                    and all(shape[k] == record[k] for k in ("channels", "chunks")),
                    name,
                )
                r = Replay(raw, case)
                profiles[name] = profile(r, pool)
                doc["items"][name] = dict(
                    group=group,
                    recipe=recipe,
                    original=record["xml"],
                    sha256=digest(raw),
                    channels=r.width,
                    chunks=r.chunks,
                )
                emit(name + ".xml", raw)
            for a, b in itertools.combinations(sorted(profiles), 2):
                doc["pairs"][key(a, b)] = compare(profiles[a], profiles[b])
            print(
                group,
                len(profiles),
                "XML",
                len(pool),
                "unique route signatures",
                flush=True,
            )
        require(len(doc["items"]) == 72 and len(doc["pairs"]) == 644, "incomplete catalog")
        emit("catalog.json", json.dumps(doc, sort_keys=True, indent=1).encode())
    print(sha(target), target)


@lru_cache(maxsize=1)
def catalog():
    require(sha(ARCHIVE) == PACK_SHA, "wrong NICusage archive")
    with zipfile.ZipFile(ARCHIVE) as src:
        doc = json.loads(src.read("catalog.json"))
    require(
        doc["source"] == SOURCE and doc["weights"] == WEIGHTS and len(doc["items"]) == 72,
        "catalog",
    )
    return doc


@lru_cache(maxsize=6)
def original(name):
    item = catalog()["items"][name]
    with zipfile.ZipFile(ARCHIVE) as src:
        raw = src.read(name + ".xml")
    require(digest(raw) == item["sha256"], "stale original")
    return raw


def xml(name, case, buf):
    require(catalog()["items"][name]["group"] == case.group, "wrong operator or scale")
    raw = activate(original(name), case)
    return raw, geometry(raw, case, buf)


def names(group):
    return sorted(
        [n for n, v in catalog()["items"].items() if v["group"] == group],
        key=lambda n: int(n.rsplit("-", 1)[1]),
    )


def bundle(path):
    """Write directly runnable, size-specific XML files without changing the source checkout."""
    import io
    import tarfile

    require(not path.exists(), "will not replace an existing archive")
    rows = [
        [
            "path",
            "source_sha256",
            "sha256",
            "minBytes",
            "maxBytes",
            "nchunksperloop",
            "nchannels",
        ]
    ]
    with tarfile.open(path, "x:xz", preset=4) as out:

        def put(filename, content):
            info = tarfile.TarInfo(filename)
            info.size = len(content)
            out.addfile(info, io.BytesIO(content))

        for name, item in sorted(catalog()["items"].items()):
            for case in CASES.values():
                if case.group != item["group"]:
                    continue
                raw, shape = xml(name, case, case.cap)
                filename = f"{case.name}/{name}.xml"
                put(filename, raw)
                rows.append(
                    [
                        filename,
                        item["sha256"],
                        digest(raw),
                        case.mib * M,
                        case.mib * M + 1,
                        shape["chunks"],
                        shape["channels"],
                    ]
                )
        require(len(rows) == 433, "incomplete XML activation")
        data = io.StringIO()
        csv.writer(data).writerows(rows)
        put("manifest.csv", data.getvalue().encode())
    print(len(rows) - 1, "activated XMLs", sha(path), path)


READY = ARCHIVE.with_name("nicusage-sizes.tar.xz")
READY_SHA = "4fff8a53871c27e632b52ab6ae064dc9c3f05da3e9aa024e6b11fb7c767fa49c"


def prepared(target=None):
    """Never extract caller-supplied paths. Check every archived byte against a bound source."""
    import io
    import tarfile

    require(sha(READY) == READY_SHA, "wrong size-specific XML archive")
    expected = {
        f"{case.name}/{name}.xml": (case, name)
        for case in CASES.values()
        for name in names(case.group)
    }
    rows = {}
    with tarfile.open(READY, "r|xz") as src:
        for member in src:
            require(
                member.isfile() and member.name in {*expected, "manifest.csv"},
                "unexpected member",
            )
            data = src.extractfile(member).read()
            if member.name == "manifest.csv":
                manifest = list(csv.DictReader(io.StringIO(data.decode())))
                continue
            case, name = expected.pop(member.name)
            require(
                data == xml(name, case, case.cap)[0],
                "mismatched schedule " + member.name,
            )
            rows[member.name] = digest(data)
            if target is not None:
                path = target / member.name
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(".part")
                    tmp.write_bytes(data)
                    tmp.replace(path)
                require(sha(path) == rows[member.name], "changed staged XML")
    require(
        not expected
        and len(rows) == len(manifest) == 432
        and {r["path"]: r["sha256"] for r in manifest} == rows,
        "incomplete ready set",
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bundle", type=Path)
    a = parser.parse_args()
    if a.bundle:
        require(not a.pack and not a.output, "--bundle requires a single new archive path")
        bundle(a.bundle)
        return
    if a.pack:
        require(a.output and not a.output.exists(), "supply a new --output path")
        pack(a.pack, a.output)
        return
    doc = catalog()
    for g in GROUPS:
        all_names = names(g)
        for n in all_names:
            original(n)
        print(g, len(all_names), Counter(doc["items"][n]["channels"] for n in all_names))
    print(len(doc["pairs"]), "unordered pairs")
    if a.output:
        with a.output.open("x", newline="") as f:
            w = csv.writer(f)
            fields = [
                "score",
                *WEIGHTS,
                "flows",
                "equal_paths",
                "equal_routed_channels",
            ]
            w.writerow(["left", "right", *fields])
            for pair, v in doc["pairs"].items():
                w.writerow([*pair.split("|"), *(v[k] for k in fields)])


if __name__ == "__main__":
    main()

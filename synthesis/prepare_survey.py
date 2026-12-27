"""Build the content-addressed index and queue comparisons on a development host."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from repair import nic_catalog as nc
from repair.nicxml import thread_blocks
from repair.plan import CASES, require, sha
from repair.rail import matching_queues
from synthesis.rail_compare import compare, describe


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(sha(path), path)


def cross(q):
    return {k: v for k, v in q.items() if k[0] // 8 != k[1] // 8}


def build(github, ablation, out):
    sources = defaultdict(list)
    roles = defaultdict(set)
    raw_by_hash = {}
    for label, folder, count in (("test", github, 8), ("ablation", ablation, 36)):
        paths = sorted(folder.glob("*.xml"))
        require(len(paths) == count, label)
        for p in paths:
            raw = p.read_bytes()
            h = nc.digest(raw)
            sources[h].append((label, p.name, p.name))
            raw_by_hash[h] = raw
    archive = out / "syccl-survey.zip"
    with ZipFile(archive, "w") as dst:
        for h, raw in raw_by_hash.items():
            info = ZipInfo(sources[h][0][1])
            info.create_system = 3
            dst.writestr(info, raw, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(sha(archive), archive)
    for label, path, doc, ledger in (
        ("pairs", nc.ARCHIVE, nc.historical(), nc.LEDGER),
        ("rail", nc.RAIL_ARCHIVE, nc.rail(), nc.RAIL_LEDGER),
    ):
        with ZipFile(path) as src:
            for name, m in doc["items"].items():
                raw = src.read(m["path"])
                h = nc.digest(raw)
                require(h == m["sha256"] and name + ".xml" == Path(m["path"]).name, name)
                sources[h].append((label, name + ".xml", m["path"]))
                raw_by_hash[h] = raw
        with ledger.open() as f:
            for r in csv.DictReader(f):
                for side in ("initial", "final"):
                    roles[r[side + "_sha256"]].add(
                        side if r["initial"] != r["final"] else "unchanged"
                    )
    rows = []
    queues = {}
    seq = defaultdict(int)
    for h, raw in raw_by_hash.items():
        source, name, member = sources[h][0]
        family = "S" if source in ("test", "ablation") else "V"
        seq[family] += 1
        key = f"{family}{seq[family]:03}"
        meta, q = describe(raw)
        group = meta["group"]
        require(max(thread_blocks(raw, CASES[group + "-4"])) == meta["max_tbs"], name)
        rows.append(
            {
                "id": key,
                "group": group,
                "name": name,
                "sha256": h,
                "source": source,
                "member": member,
                "aliases": "|".join(s + "/" + n for s, n, _ in sources[h]),
                "roles": "|".join(sorted(roles[h])),
                "seven": int(Path(name).stem in matching_queues()),
                "channels": meta["channels"],
                "chunks": meta["chunks"],
                "max_tbs": meta["max_tbs"],
                "max_tb_steps": meta["max_tb_steps"],
            }
        )
        queues[key] = q
    require(
        seq == {"S": 43, "V": 194} and sum(r["seven"] for r in rows) == 7, "unexpected releases"
    )
    save(out / "survey-catalog.csv", rows)
    pairs = []
    for s in rows:
        if not s["id"].startswith("S"):
            continue
        for v in rows:
            if v["id"].startswith("V") and (s["group"], s["chunks"]) == (v["group"], v["chunks"]):
                a, b = queues[s["id"]], queues[v["id"]]
                x, y = compare(a, b)
                u, w = compare(cross(a), cross(b))
                pairs.append(
                    {
                        "syccl": s["id"],
                        "vericcl": v["id"],
                        "send": x,
                        "queue": y,
                        "inter_send": u,
                        "inter_queue": w,
                    }
                )
    save(out / "survey-queues.csv", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("github", "ablation", "out"):
        p.add_argument(a, type=Path)
    build(**vars(p.parse_args()))

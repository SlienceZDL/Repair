"""Build the directed release from completed generate.py jobs, never from mixed endpoints."""

import argparse
import csv
import io
import json
import math
import os
import zipfile
from collections import defaultdict
from pathlib import Path

from repair.nic_catalog import ROOT, WEIGHTS, compare, digest, key, profile
from repair.nicxml import Replay, geometry
from repair.plan import CASES, PIN, M, require, sha
from repair.targets import GROUPS

CHECKS = ["semantic", "storage", "endpoint", "deadlock", "xml", "launch", "compatibility", "prediction"]
SIDES = ("initial", "final")


def collect(work):
    gen = sha(ROOT / "synthesis/generate.py")
    rows = {}
    content = {}
    for file in sorted(work.rglob("*.zip")):
        with zipfile.ZipFile(file) as src:
            record = json.loads(src.read("pair.json"))
            if not record["changed"]:
                continue
            c = CASES[record["case"]]
            job = record["job"]
            case, strategy, buf, k, w, k2, w2, mode = job.split("_")
            a, b = (record[s] for s in SIDES)
            require(
                job == file.stem
                and job not in rows
                and c.name == case
                and record["generator"] == gen
                and record["vericcl"] == PIN
                and record["model"].startswith("initial-")
                and strategy == record["strategy"]
                and int(buf) == record["buffer_mib"]
                and not record["failures"]
                and record["candidate_count"] >= 2
                and int(record["node"]) in (3, 4, 131, 132)
                and a["xml"] != b["xml"]
                and a["origin"] == "initial"
                and a["t_us"] > b["t_us"] > 0
                and math.isfinite(a["t_us"]),
                job,
            )
            if mode != "local":
                branch = "structure" if k == k2 else mode
                require(
                    b["origin"] == branch + "_repair"
                    and record["stop"] == "searched_" + branch
                    and any(
                        r["incumbent_retained"]
                        and not r["outer_round_reset"]
                        and r["budget_stage"] == "repair"
                        and r["kind"] == branch
                        and r["slice_bytes"] == b["slice_bytes"]
                        and r["channels"] == int(w2)
                        for r in record["branches"]
                    ),
                    job + " branch",
                )
            else:
                require(
                    b["origin"] not in ("initial", "initial_correctness_repair"), "no local change"
                )
            for side, tiles, width in zip(SIDES, (k, k2), (w, w2), strict=True):
                raw = src.read(side + ".xml")
                info = record[side]
                shape = geometry(raw, c, int(buf))
                require(
                    info["checks"] == dict.fromkeys(CHECKS, "valid")
                    and digest(raw) == info["xml"]
                    and info["slice_bytes"] == shape["chunk_bytes"]
                    and all(info[x] == shape[x] for x in ("channels", "chunks")),
                    job + " boundary",
                )
                if mode != "local" or side == "initial":
                    require(
                        shape["channels"] == int(width)
                        and shape["chunks"] == int(tiles) * (8 if c.op == "ar" else c.ranks),
                        job + " domain",
                    )
                content[info["xml"]] = raw
            rows[job] = record
    return rows, content


def release(work, out):
    require(os.getenv("REPAIR_ON_SITE") != "1", "development only")
    rows, content = collect(work)
    doc = dict(
        source=PIN,
        generator=sha(ROOT / "synthesis/generate.py"),
        patch=sha(ROOT / "synthesis/symmetric-repair.patch"),
        checks=CHECKS,
        weights=WEIGHTS,
        items={},
        pairs={},
    )
    ledger = []
    for group in GROUPS:
        cases = [c for c in CASES.values() if c.group == group]
        jobs = [r for r in rows.values() if CASES[r["case"]].group == group]
        table = {r[s]["xml"]: r[s] for r in jobs for s in SIDES}
        ids = sorted(table, key=lambda d: (table[d]["chunks"], table[d]["channels"], d))
        labels = {d: f"vericcl-{group}-{i}" for i, d in enumerate(ids, 1)}
        profiles, pool = {}, {}
        for d, name in labels.items():
            raw = content[d]
            for c in cases:
                for b in (c.cap, c.cap // 2, c.cap // 4):
                    shape = geometry(raw, c, b)
                    require(
                        shape["passes"] * shape["step_bytes"] * shape["chunks"] == c.mib * M, name
                    )
            r = Replay(raw, cases[0])
            profiles[name] = profile(r, pool)
            doc["items"][name] = dict(
                path=f"{group}/{name}.xml", group=group, sha256=d, channels=r.width, chunks=r.chunks
            )
        directed = defaultdict(list)
        for job in jobs:
            directed[tuple(labels[job[s]["xml"]] for s in SIDES)].append(job)
        by_id = lambda t: tuple(int(v.rsplit("-", 1)[1]) for v in t)
        for i, (a, b) in enumerate(sorted(directed, key=by_id), 1):
            pid = f"vericcl-{group}-p{i:04d}"
            records = directed[a, b]
            doc["pairs"][key(a, b)] = dict(
                pair_id=pid,
                source_mib=sorted({CASES[j["case"]].mib for j in records}),
                **compare(profiles[a], profiles[b]),
            )
            for j in sorted(records, key=lambda j: (CASES[j["case"]].mib, j["job"])):
                ledger.append(
                    dict(
                        pair_id=pid,
                        case=j["case"],
                        initial=a,
                        final=b,
                        synth_buf_mib=j["buffer_mib"],
                        node="node" + str(j["node"]),
                        job=j["job"],
                        repair=j["final"]["origin"],
                        initial_channels=j["initial"]["channels"],
                        final_channels=j["final"]["channels"],
                        initial_chunks=j["initial"]["chunks"],
                        final_chunks=j["final"]["chunks"],
                        initial_model_us=j["initial"]["t_us"],
                        final_model_us=j["final"]["t_us"],
                        model=j["model"],
                        checks="valid/valid",
                        initial_sha256=j["initial"]["xml"],
                        final_sha256=j["final"]["xml"],
                    )
                )
        counts = [len({j["pair_id"] for j in ledger if j["case"] == c.name}) for c in cases]
        print(
            group,
            len(jobs),
            len(directed),
            len(ids),
            len({b for a, b in directed}),
            counts,
            flush=True,
        )
        require(min(counts) > 0, "empty source workload")
    csvio = io.StringIO()
    w = csv.DictWriter(csvio, fieldnames=list(ledger[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(ledger)
    data = csvio.getvalue().encode()
    doc["ledger"] = digest(data)
    out.mkdir(exist_ok=True, parents=True)
    target = out / "vericcl-pairs.zip"
    (out / "pairs.csv").write_bytes(data)
    with zipfile.ZipFile(target, "w") as z:

        def add(name, binary):
            z.writestr(
                zipfile.ZipInfo(name), binary, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
            )

        for item in doc["items"].values():
            add(item["path"], content[item["sha256"]])
        add("catalog.json", json.dumps(doc, sort_keys=True, separators=(",", ":")).encode())
    print(
        len(rows),
        len(doc["pairs"]),
        len(content),
        sum(map(len, content.values())),
        sha(target),
        doc["ledger"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    release(a.work, a.out)

"""Package verified native XML, retaining unchanged incumbents for standalone bandwidth tests."""

import argparse
import csv
import io
import json
import math
import os
import zipfile
from collections import defaultdict
from pathlib import Path

from pack import CHECKS, SIDES
from rail_generate import REVISION, SOURCE, jobs
from repair.nic_catalog import ROOT, compare, digest, historical, key, profile
from repair.nicxml import MAX_TBS, Replay, check_launch, geometry
from repair.plan import CASES, M, require, sha
from repair.targets import GROUPS


def collect(work):
    expected = set(jobs())
    records, xml = {}, {}
    for f in sorted(work.rglob("*.zip")):
        with zipfile.ZipFile(f) as z:
            rec = json.loads(z.read("pair.json"))
            j = rec["job"]
            require(j in expected and j == f.stem and j not in records, j)
            case, strategy, buf, k, w, k2, w2, _ = j.split("_")
            c = CASES[case]
            initial, final = (rec[s] for s in SIDES)
            changed = initial["xml"] != final["xml"]
            branch = "structure" if k == k2 else "partition"
            require(
                rec["generator"] == sha(ROOT / "synthesis/generate.py")
                and rec["vericcl"] == REVISION
                and rec["strategy"] == strategy
                and rec["case"] == case
                and rec["model"].startswith("initial-")
                and rec["node"] in ("node3", "node4", "node131", "node132")
                and rec["buffer_mib"] == int(buf) == c.cap
                and rec["candidate_count"] >= 2
                and not rec["failures"]
                and rec["stop"] == "searched_" + branch
                and rec["changed"] == changed
                and initial["origin"] == "initial"
                and math.isfinite(initial["t_us"])
                and final["t_us"] > 0
                and any(
                    b["kind"] == branch
                    and b["incumbent_retained"]
                    and b["budget_stage"] == "repair"
                    and not b["outer_round_reset"]
                    and b["channels"] == int(w2)
                    and b["slice_bytes"] == initial["slice_bytes"] * int(k) // int(k2)
                    for b in rec["branches"]
                ),
                j + " provenance",
            )
            if changed:
                require(
                    final["origin"] == branch + "_repair" and final["t_us"] < initial["t_us"],
                    j + " adoption",
                )
            else:
                require(initial == final, j + " incumbent")
            for s in SIDES:
                p = rec[s]
                raw = z.read(s + ".xml")
                shape = geometry(raw, c, c.cap)
                tiles, channels = (k2, w2) if changed and s == "final" else (k, w)
                require(
                    p["checks"] == dict.fromkeys(CHECKS, "valid")
                    and digest(raw) == p["xml"]
                    and shape["chunk_bytes"] == p["slice_bytes"]
                    and shape["channels"] == p["channels"] == int(channels)
                    and shape["chunks"]
                    == p["chunks"]
                    == int(tiles) * (8 if c.op == "ar" else c.ranks),
                    j + " endpoint",
                )
                xml[p["xml"]] = raw
            records[j] = rec
    require(set(records) == expected, "missing jobs: " + str(sorted(expected - set(records))[:10]))
    return records, xml


def release(work, out):
    require(os.getenv("REPAIR_ON_SITE") != "1", "development only")
    records, xml = collect(work)
    old = historical()["items"]
    known = {item["sha256"]: n for n, item in old.items()}
    items, pairs, rows = {}, {}, []
    for group in GROUPS:
        cases = [c for c in CASES.values() if c.group == group]
        runs = [r for r in records.values() if CASES[r["case"]].group == group]
        info = {r[s]["xml"]: r[s] for r in runs for s in SIDES}
        index = sum(r["group"] == group for r in old.values())
        profiles, pool, names, edges = {}, {}, {}, defaultdict(list)
        for d in sorted(info, key=lambda x: (info[x]["chunks"], info[x]["channels"], x)):
            if d not in known:
                index += 1
                known[d] = f"vericcl-{group}-{index}"
            name = names[d] = known[d]
            raw = xml[d]
            peak = check_launch(raw, cases[0])
            for c in cases:
                for b in (4, 16):
                    shape = geometry(raw, c, b)
                    require(
                        shape["passes"] * shape["step_bytes"] * shape["chunks"] == c.mib * M, name
                    )
            replay = Replay(raw, cases[0])
            profiles[name] = profile(replay, pool)
            items[name] = dict(
                path=f"{group}/{name}.xml",
                group=group,
                sha256=d,
                channels=replay.width,
                chunks=replay.chunks,
                max_tbs=peak,
            )
        for rec in runs:
            first, last = [names[rec[s]["xml"]] for s in SIDES]
            if first != last:
                edges[key(first, last)].append(CASES[rec["case"]].mib)
            rows.append(
                dict(
                    case=rec["case"],
                    job=rec["job"],
                    node=rec["node"],
                    strategy=rec["strategy"],
                    buffer_mib=rec["buffer_mib"],
                    initial=first,
                    final=last,
                    adopted=int(rec["changed"]),
                    initial_model_us=rec["initial"]["t_us"],
                    final_model_us=rec["final"]["t_us"],
                    initial_sha256=rec["initial"]["xml"],
                    final_sha256=rec["final"]["xml"],
                    checks="valid/valid",
                )
            )
        for i, (k, sizes) in enumerate(sorted(edges.items()), 1):
            a, b = k.split("|")
            pairs[k] = dict(
                pair_id=f"vericcl-{group}-r{i:04d}",
                source_mib=sorted(set(sizes)),
                **compare(profiles[a], profiles[b]),
            )
        print(group, len(info), "XMLs", len(runs), "solves", len(edges), "directed pairs")
    out.mkdir(parents=True, exist_ok=True)
    ledger = out / "rail-jobs.csv"
    buf = io.StringIO()
    csvout = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    csvout.writeheader()
    csvout.writerows(sorted(rows, key=lambda r: r["job"]))
    ledger.write_bytes(buf.getvalue().encode())
    doc = dict(
        source=REVISION,
        tree=SOURCE,
        ledger=sha(ledger),
        checks=CHECKS,
        limit=MAX_TBS,
        scripts={f: sha(ROOT / "synthesis" / f) for f in ("generate.py", "rail_generate.py")},
        items=items,
        pairs=pairs,
    )
    pack = out / "vericcl-rail.zip"
    with zipfile.ZipFile(pack, "w") as z:

        def put(name, data):
            z.writestr(
                zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
            )

        put("catalog.json", json.dumps(doc, sort_keys=True).encode())
        for item in items.values():
            put(item["path"], xml[item["sha256"]])
    print(sha(pack), sha(ledger))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    release(a.jobs, a.output)

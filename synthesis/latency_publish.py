"""Deduplicate only byte-identical native XMLs, after cross-size symbolic replay."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from latency_generate import PIN, jobs

from repair import survey_data as sd
from repair.nicxml import thread_blocks
from repair.plan import CASES, require, sha
from repair.survey_worker import SWEEP


def publish(root, out):
    old = {r["sha256"]: r for r in sd.catalog().values() if r["id"].startswith("V")}
    indexes = defaultdict(int)
    for r in old.values():
        indexes[r["group"]] = max(indexes[r["group"]], int(r["name"][:-4].split("-")[-1]))
    next_id = max(int(r["id"][1:]) for r in old.values())
    trials = {}
    for p in root.glob("node*/result/*.zip"):
        require(p.stem not in trials, "duplicate trial")
        trials[p.stem] = p
    require(set(trials) == set(jobs()), "incomplete search")
    proofs = {}
    for path in sorted((root / "approvals").glob("node*")):
        for line in path.read_text().splitlines():
            h, group, mib, status = line.split()
            key = (h, group, int(mib))
            require(status == "PASS" and key not in proofs, "invalid replay receipt")
            proofs[key] = path.name
    ledger, items, xmls, replay = [], {}, {}, []
    for job in jobs():
        p = trials[job]
        with ZipFile(p) as z:
            d = json.loads(z.read("pair.json"))
            case = CASES[job.split("_")[0]]
            g = case.group
            require(
                d["vericcl"] == PIN
                and d["job"] == job
                and d["case"] == case.name
                and d["node"] == p.parents[1].name
                and not d["failures"]
                and d["generator"] == sha(Path(__file__).with_name("generate.py"))
                and d["candidate_count"] >= 2
                and d["buffer_mib"] == case.cap,
                f"generation metadata: {job}",
            )
            row = {
                "case": case.name,
                "job": job,
                "node": d["node"],
                "strategy": d["strategy"],
                "buffer_mib": case.cap,
                "branch": d["stop"],
                "adopted": int(d["changed"]),
            }
            for side in ("initial", "final"):
                m = d[side]
                raw = z.read(side + ".xml")
                h = sha256(raw).hexdigest()
                require(
                    h == m["xml"]
                    and len(m["checks"]) == 8
                    and set(m["checks"].values()) == {"valid"}
                    and m["t_us"] > 0,
                    "unverified output",
                )
                if h not in items:
                    prior = old.get(h)
                    if prior:
                        require(sd.xml(prior) == raw and prior["group"] == g, "origin mismatch")
                        name, ident = prior["name"], prior["id"]
                    else:
                        indexes[g] += 1
                        next_id += 1
                        name, ident = f"vericcl-{g}-{indexes[g]}.xml", f"V{next_id:03}"
                    rt = ET.fromstring(raw)
                    tbs = max(thread_blocks(raw, case))
                    item = {
                        "id": ident,
                        "group": g,
                        "name": name,
                        "sha256": h,
                        "source": "latency",
                        "member": g + "/" + name,
                        "channels": m["channels"],
                        "chunks": m["chunks"],
                        "max_tbs": tbs,
                        "max_tb_steps": max(len(tb) for gpu in rt for tb in gpu),
                        "reused": int(bool(prior)),
                    }
                    sd.validate(item, raw)
                    require(sd.candidate(item), "ineligible XML")
                    items[h], xmls[h] = item, raw
                    for mib in SWEEP:
                        replay.append(
                            {
                                "id": ident,
                                "sha256": h,
                                "mib": mib,
                                "buffers": "4|16",
                                "node": proofs.pop((h, g, mib)),
                                "safety": "valid",
                            }
                        )
                require(items[h]["group"] == g and xmls[h] == raw, "XML identity")
                row[side] = items[h]["id"]
                row[side + "_model_us"] = m["t_us"]
                row[side + "_sha256"] = h
            require(
                (row["initial"] != row["final"]) == d["changed"]
                and row["initial_model_us"] >= row["final_model_us"],
                "model selection",
            )
            ledger.append(row)
    require(not proofs and len({r["id"] for r in items.values()}) == len(items), "cross references")
    out.mkdir(parents=True, exist_ok=True)
    sd.save(out / "latency-jobs.csv", ledger)
    sd.save(out / "latency-catalog.csv", items.values())
    sd.save(out / "latency-checks.csv", replay)
    with ZipFile(out / "vericcl-latency.zip", "w") as dest:
        for h, item in items.items():
            dest.writestr(
                ZipInfo(item["member"]), xmls[h], compress_type=ZIP_DEFLATED, compresslevel=9
            )
    print(
        len(ledger),
        "trials,",
        sum(r["adopted"] for r in ledger),
        "changed,",
        len(items),
        "XMLs,",
        len(replay) * 2,
        "checks",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    publish(args.root, args.out)

"""Describe released schedules without timing them. Normalize send offsets, including AG aliases."""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

from rail_compare import compare, describe

from repair import survey_data as sd
from repair.latency_data import release


def features(raw):
    root = ET.fromstring(raw)
    metrics = []
    for gpu in root:
        i = int(gpu.get("id"))
        remote = [t for t in gpu if int(t.get("send")) >= 0 and int(t.get("send")) // 8 != i // 8]
        metrics.append(
            {
                "tbs": len(gpu),
                "steps": sum(map(len, gpu)),
                "longest_tb": max(map(len, gpu)),
                "explicit_waits": sum(int(s.get("depid")) >= 0 for t in gpu for s in t),
                "inter_send_tbs": len(remote),
                "inter_sends": sum(s.get("type") == "s" for t in remote for s in t),
                "scratch_slots": int(gpu.get("s_chunks", "0")),
            }
        )
    return {"max_" + k: max(v[k] for v in metrics) for k in metrics[0]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    items, _, roles, _ = release()
    tables = {}
    result = []
    for ident, r in items.items():
        raw = sd.xml(r)
        tables[ident] = describe(raw)[1]
        result.append(
            dict(
                id=ident,
                name=r["name"],
                channels=r["channels"],
                chunks=r["chunks"],
                **features(raw),
            )
        )
    args.out.mkdir(exist_ok=True, parents=True)
    sd.save(args.out / "structure.csv", result)
    comparisons = []
    for s in items.keys() - roles.keys():
        for v in roles:
            if (items[s]["group"], items[s]["chunks"]) != (items[v]["group"], items[v]["chunks"]):
                continue
            sends, queues = compare(tables[s], tables[v])
            comparisons.append(
                {"syccl": s, "vericcl": v, "send_overlap": sends, "same_send_queues": queues}
            )
    sd.save(
        args.out / "control-queues.csv",
        sorted(comparisons, key=lambda x: (x["syccl"], x["vericcl"])),
    )


if __name__ == "__main__":
    main()

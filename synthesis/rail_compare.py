"""Compare directed send schedules. Use on development hosts with reference files only."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from repair.nic_catalog import digest, rail, rail_bytes
from repair.plan import M, SIZES, require


def describe(raw):
    root = ET.fromstring(raw)
    ranks, count, width = (int(root.get(k)) for k in ("ngpus", "nchunksperloop", "nchannels"))
    op = {"allgather": "ag", "allreduce": "ar"}[root.get("coll")]
    queues = defaultdict(list)
    require(
        root.get("inplace") == "1"
        and root.get("proto") == "Simple"
        and ranks in (16, 32)
        and len(root) == ranks,
        "expected A100-sized Simple input",
    )
    tb = max(map(len, root))
    scratch = {}
    if any(t.get("type") == "s" and t.get("srcbuf") == "s" for t in root.iter("step")):
        # For a VeriCCL temporary use the logical chunk, never the scratch address.
        from repair.nicxml import Replay
        from repair.plan import Case

        replay = Replay(raw, Case(op, ranks // 8, 4))
        for send, recv in replay.paired.items():
            ids = replay.sources["v-" + replay.ident[recv]]
            scratch[send] = min(ids) % replay.count if op == "ar" else min(ids)

    for gpu in root:
        rank = int(gpu.get("id"))
        for block in gpu:
            dst = int(block.get("send"))
            ch = int(block.get("chan"))
            for step in block:
                if step.get("type") != "s":
                    continue
                # In-place AG local input is an alias for its rank segment of the output.
                require(step.get("srcbuf") in ("i", "o", "s") and dst >= 0, "unsupported send")
                off = int(step.get("srcoff"))
                if step.get("srcbuf") == "s":
                    off = scratch[rank, int(block.get("id")), int(step.get("s"))]
                if op == "ag" and step.get("srcbuf") == "i":
                    off += rank * count // ranks
                queues[rank, dst, ch].extend(range(off, off + int(step.get("cnt"))))
    inter = {k: v for k, v in queues.items() if k[0] // 8 != k[1] // 8}
    meta = dict(
        group=f"{op}-{ranks // 8}x8",
        chunks=count,
        channels=width,
        max_tbs=tb,
        max_tb_steps=max(len(t) for g in root for t in g),
        inter_chunks=sum(map(len, inter.values())),
        directed_inter_peers=len({k[:2] for k in inter}),
        inter_queues=len(inter),
        max_inter_queue=max(map(len, inter.values())),
        divides_six_fp32=all(s * M % (4 * count) == 0 for s in SIZES),
        fits_108=tb <= 108,
        power_of_two_width=width in (1, 2, 4, 8),
    )
    return meta, dict(queues)


def compare(ref, native):
    def sends(q):
        return Counter((a, b, c, j) for (a, b, c), offsets in q.items() for j in offsets)

    a, b = map(sends, (ref, native))
    return (
        (a & b).total() / max(a.total(), b.total()),
        sum(ref.get(k) == native.get(k) for k in ref.keys() | native.keys())
        / len(ref.keys() | native.keys()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("syccl", type=Path, help="test/master/SyCCL")
    p.add_argument("--ag", type=Path, help="independent SyCCL-ablation/xml")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    native = {n: describe(rail_bytes(n)) for n in rail()["items"]}
    refs = sorted(args.syccl.glob("*.xml"))
    if args.ag:
        refs += sorted(args.ag.glob("syccl-ag-?x8-*.xml"))
    rows = []
    for f in refs:
        raw = f.read_bytes()
        meta, queues = describe(raw)
        matches = [
            (compare(queues, q), n)
            for n, (m, q) in native.items()
            if (m["group"], m["chunks"]) == (meta["group"], meta["chunks"])
        ]
        (sends, ordered), name = max(matches, default=((None, None), ""))
        cross_sends, cross_queues = None, None
        if name:

            def cross_host(table):
                return {key: values for key, values in table.items() if key[0] // 8 != key[1] // 8}

            cross_sends, cross_queues = compare(cross_host(queues), cross_host(native[name][1]))
        rows.append(
            dict(
                reference=f.name,
                sha256=digest(raw),
                **meta,
                closest_same_chunks=name,
                same_send_fraction=sends,
                exact_queue_fraction=ordered,
                inter_send_fraction=cross_sends,
                exact_inter_queue_fraction=cross_queues,
            )
        )
    with args.output.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

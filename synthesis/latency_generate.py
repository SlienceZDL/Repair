"""CPU-only search for short dependency chains and alternative rail ownership."""

import argparse
import json
import socket
from pathlib import Path

import generate
import vericcl
from rail_generate import capped_config, source_hash

from repair.plan import CASES, M, require

PIN = "0b6e886e147b8fc881cc35cf50e86137ba36a2cf"
SOURCE = "47f81d646642e104e464612cbced75a235fc1a7896e110ce3c5c1952d4d473db"


def config(case, buf, strategy, tiles, new_tiles):
    docs = capped_config(case, buf, strategy, tiles, new_tiles)
    if strategy == "paired":
        require(case.op == "ar", "paired owners require AR")
        # Four owners per tile. The normalized total for AR is the whole array.
        sk = docs["sketch"]
        sk["hyperparameters"]["slice_size_bytes"] = case.total // (4 * tiles)
        sk["symbolic"]["loop_iterations"] = max(
            3, case.total // (4 * min(tiles, new_tiles)) // (buf * M // 2)
        )
    return docs


def grid(c):
    # (sketch, tiles, width, repair tiles, repair width). Keep old winners
    # as controls, even when the exact nominal score favors a different XML.
    if c.op == "ag":
        yield "direct", 1, 1, 2, 2
        yield "compact", 1, 1, 2, 2
        yield "compact", 1, 2, 2, 4
        yield "split", 1, 2, 2, 4
        yield "split", 2, 2, 1, 2
        if c.mib >= 16:
            yield "compact", 4, 4, 2, 2
            yield "split", 4, 4, 2, 2
            yield "split", 4, 2, 4, 4
            yield "direct", 8, 4, 4, 4
        if c.mib >= 64:
            yield "compact", 4, 8, 4, 4
            yield "split", 8, 8, 4, 4
            yield "direct", 8, 8, 4, 4
            if c.nodes == 2:
                # Disentangle lexical vs numeric FIFO ties at 256 chunks
                # and four lanes. The existing direct-8 anchor stays in the pool.
                yield "interleaved", 16, 4, 8, 4
                yield "direct", 16, 4, 8, 4
                yield "direct", 16, 8, 8, 8
    else:
        yield "balanced", 2, 2, 1, 1
        yield "paired", 1, 1, 2, 2
        yield "paired", 1, 2, 2, 4
        yield "paired", 2, 2, 1, 2
        yield "compact", 1, 1, 2, 2
        yield "compact", 1, 2, 2, 2
        yield "split", 1, 2, 2, 4
        yield "split", 2, 2, 1, 2
        yield "duplex", 1, 1, 2, 2
        yield "duplex", 1, 2, 2, 4
        if c.mib >= 16:
            yield "paired", 4, 4, 2, 2
            yield "compact", 4, 4, 2, 2
            yield "split", 4, 4, 2, 4
            yield "duplex", 4, 4, 2, 4
        if c.mib >= 64:
            yield "paired", 8, 8, 4, 4
            yield "split", 4, 8, 4, 4
            if c.nodes == 2:
                yield "compact", 8, 8, 4, 4
                yield "striped", 16, 4, 8, 4


def jobs():
    for c in CASES.values():
        for strategy, k, w, k2, w2 in grid(c):
            yield f"{c.name}_{strategy}_{c.cap}_{k}_{w}_{k2}_{w2}_partition"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", nargs="?")
    parser.add_argument("--node", default=socket.gethostname())
    parser.add_argument("--dest", type=Path, default=Path("out"))
    parser.add_argument("--inputs", type=Path, help="write the exact four input documents and stop")
    a = parser.parse_args()
    if not a.job:
        print(*jobs(), sep="\n")
        return
    require(a.job in set(jobs()), "unlisted synthesis job")
    require(source_hash(Path(vericcl.__file__).resolve().parents[1]) == SOURCE, "VeriCCL tree")
    if a.inputs:
        name, st, b, k, _, k2, _, _ = a.job.split("_")
        docs = config(CASES[name], int(b), st, int(k), int(k2))
        a.inputs.mkdir(parents=True, exist_ok=False)
        for key, doc in docs.items():
            (a.inputs / (key + ".json")).write_text(json.dumps(doc, indent=2) + "\n")
        return
    # These bindings, as in rail_generate, live in one isolated process.
    generate.config, generate.PIN = config, PIN
    generate.run(a.job, a.dest, a.node)


if __name__ == "__main__":
    main()

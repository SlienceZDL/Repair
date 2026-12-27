"""Generate direct-rail candidates with the existing offline VeriCCL workflow."""

import argparse
import hashlib
import socket
from pathlib import Path

import generate
import vericcl
from repair.plan import CASES, require

REVISION = "cf0b71fe1030f446d30e34c26f5f4e9adb9d5070"
SOURCE = "1cfb37f65fb9a30152daf84250d506eb13b0ecb4d5516c4f3ff7fd64ac15f487"


def source_hash(root):
    h = hashlib.sha256()
    for pat in ("vericcl/**/*.py", "native/src/*", "native/include/*", "native/CMakeLists.txt"):
        for path in sorted(root.glob(pat)):
            if path.is_file():
                h.update(path.relative_to(root).as_posix().encode() + b"\0")
                h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def grid(c):
    # (sketch, tiles, seed width, repair tiles, repair width)
    if c.op == "ag":
        yield "interleaved", 8, 4, 4, 4
        if c.nodes == 4:
            yield "interleaved", 4, 4, 2, 2
            yield "interleaved", 2, 2, 4, 4
        yield "direct", 1, 1, 2, 2
        yield "striped", 1, c.nodes, 2, 4
        yield "striped", 2, 4, 4, 4
        yield "direct", 2, 2, 1, 1
        yield "direct", 4, 4, 2, 2
        yield "balanced", 2, 4, 1, 2
        yield "pipeline", 4, 8 if c.nodes == 2 else 2, 4, 4
        yield "direct", 8, 8, 4, 4
        yield "direct", 8, 4, 4, 4
        if c.nodes == 4:
            yield "striped", 2, 8, 1, 4
        if c.mib >= 64:
            yield "direct", 16, 8, 8, 8
    else:
        n = c.nodes
        yield "interleaved", n, 2, 2 * n, 4
        yield "interleaved", 2 * n, 4, n, 2
        yield "interleaved", 4 * n, 8, 2 * n, 4
        if n == 2:
            yield "interleaved", 8 * n, 8, 4 * n, 8
        yield "direct", 1, 1, n, 2
        yield "striped", 2, 2, n, 4
        yield "direct", n, 2, n * 2, 4
        yield "pipeline", n, 2, n * 2, 4
        yield "balanced", n, 2, n * 2, 4
        yield "striped", n, 4, n, 2
        yield "pipeline", n * 2, 4, n, 2
        yield "direct", n * 2, 4, n, 2
        yield "striped", 8, 8, 4, 4
        yield "pipeline", 16, 8, 8, 4
        if c.mib >= 16:
            yield "direct", 16, 8, 8, 4
            yield "striped", 16, 4, 8, 4
            yield "balanced", 8, 4, 4, 2


def jobs():
    for c in CASES.values():
        for strategy, k, w, k2, w2 in grid(c):
            yield f"{c.name}_{strategy}_{c.cap}_{k}_{w}_{k2}_{w2}_partition"


_base_config = generate.config


def capped_config(*args, **kwargs):
    docs = _base_config(*args, **kwargs)
    docs["runtime"].setdefault("limits", {})["tbs_per_rank"] = 108
    return docs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", nargs="?")
    p.add_argument("--node", default=socket.gethostname())
    p.add_argument("--dest", type=Path, default=Path("out"))
    a = p.parse_args()
    if not a.job:
        print(*jobs(), sep="\n")
        return
    require(a.job in set(jobs()), "unlisted synthesis job")
    require(
        source_hash(Path(vericcl.__file__).resolve().parents[1]) == SOURCE, "VeriCCL tree changed"
    )
    # Keep the published generator byte-for-byte reproducible. These
    # bindings apply to this one job in this CLI process only.
    generate.config = capped_config
    generate.PIN = REVISION
    generate.run(a.job, a.dest, a.node)


if __name__ == "__main__":
    main()

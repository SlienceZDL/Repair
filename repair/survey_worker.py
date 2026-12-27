"""One MPI rank, with NCCL diagnostics in an anonymous Linux memory file."""

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass

from . import bench, rank, site
from .plan import BASE, CASES, HOSTS, M, require, sha

SWEEP = tuple(2**i for i in range(2, 12))


@dataclass(frozen=True)
class Point:
    op: str
    ranks: int
    mib: int

    @property
    def total(self):
        return self.mib * M // (self.ranks if self.op == "ag" else 1)


def machines(code):
    require(
        re.fullmatch(r"(?:[0-3]{2}|0123)", code) and len(set(code)) == len(code), "placement code"
    )
    return tuple(HOSTS[4][int(c)] for c in code)


def staged(token):
    require(re.fullmatch("[a-f0-9]{32}", token), "survey token")
    return BASE / "xml" / f"survey-{token}.xml"


def anonymous_file(name):
    """Return an unnamed descriptor on Linux, including standalone Python without memfd."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name)
    # TemporaryFile uses O_TMPFILE or unlinks the path immediately. dup
    # keeps the descriptor alive until the caller is done with /proc/.../fd.
    with tempfile.TemporaryFile(dir="/dev/shm") as stream:
        return os.dup(stream.fileno())


def parameters(case, mode):
    args = rank.parameters(case, mode)
    args[1], args[3] = str(SWEEP[0] * M), str(SWEEP[-1] * M)
    return args + ["-f", "2"]


def parse(text, case, mode, token, *, paired=False, fixed=False):
    """Reject partial launches, including a single missing validation or rank."""
    w, n, c = rank.MODES[mode]
    sizes = (case.mib,) if fixed else SWEEP
    header = f"nThread 1 nGpus 1 minBytes {SWEEP[0] * M} maxBytes {SWEEP[-1] * M} step: 2(factor) warmup iters: {w} iters: {n} agg iters: 1 validation: {c} graph: 0"
    if fixed:
        bench.parse(text, case, mode)
        header = f"nThread 1 nGpus 1 minBytes {case.mib * M} maxBytes {case.mib * M} "
    flat = " ".join(text.split())
    require(
        flat.count(header) == 1
        and flat.count("nThread ") == 1
        and len(re.findall(r"Out of bounds values\s*:\s*0\s+OK", flat)) == 1
        and "FAILED" not in text
        and "NCCL WARN" not in text,
        "summary",
    )
    ack = re.findall(r"^SV_OK (\w+) (\d+) (\d+)$", text, re.MULTILINE)
    hits = (1 + n + c) * len(sizes) if mode == "check" else 0
    require(
        sorted((t, int(i), int(h)) for t, i, h in ack)
        == [(token, i, hits) for i in range(case.ranks)],
        "receipts",
    )
    table = [r.split() for r in text.splitlines() if re.match(r"^\s*\d+\s+\d+\s+", r)]
    require(len(table) == len(sizes) and all(len(r) == 13 for r in table), "truncated")
    result = {}
    for m, row in zip(sizes, table, strict=True):
        point = Point(case.op, case.ranks, m)
        values = bench.parse_row(row, point, c)
        if paired:
            # Keep the source column explicit. This is a paired NCCL proxy,
            # not an independent NCCL in-place launch.
            oop = bench.parse_row(row[:5] + row[9:] + row[5:9], point, c)
            values.update(oop=oop["algbw"], oop_us=oop["time_us"])
        result[m] = values
    return result


def execute(case, mode, b, token, path, code, *, fixed=False):
    hosts = machines(code)
    i = int(os.environ["OMPI_COMM_WORLD_RANK"])
    require(
        len(hosts) == case.nodes
        and 0 <= i < case.ranks
        and int(os.environ["OMPI_COMM_WORLD_SIZE"]) == case.ranks
        and int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"]) == i % 8,
        "rank placement",
    )
    site.identity(hosts[i // 8])
    with os.fdopen(anonymous_file("survey"), "w+b") as log:
        fd = log.fileno()
        exe, env = rank.runtime(case, mode, b, path, f"/proc/self/fd/{fd}")
        # The benchmark inherits Open MPI's process environment and stdout. No log file on disk.
        args = rank.parameters(case, mode) if fixed else parameters(case, mode)
        subprocess.run([str(exe), *args], env=env, pass_fds=(fd,), check=True)
        log.seek(0)
        text = log.read().decode()
    sizes = (case.mib,) if fixed else SWEEP
    hits = sum(rank.audit(text, Point(case.op, case.ranks, m), mode, b, path, i) for m in sizes)
    print("SV_OK", token, i, hits, flush=True)


def main():
    action, *args = sys.argv[1:]
    if action == "clean":
        host, token, digest = args
        site.identity(host)
        p = staged(token)
        if p.exists():
            require(not p.is_symlink() and sha(p) == digest, "unexpected staged data")
            p.unlink()
        print("true")
        return
    key, mode, b, digest, token, code, *options = args
    require(options in ([], ["fixed"]), "worker protocol")
    path = staged(token)
    require(
        action == "exec" and mode in ("check", "race") and b in ("4", "16") and sha(path) == digest,
        "launch binding",
    )
    execute(CASES[key], mode, int(b), token, path, code, fixed=bool(options))


if __name__ == "__main__":
    main()

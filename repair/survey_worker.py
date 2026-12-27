"""One MPI rank, with NCCL diagnostics in an anonymous Linux memory file."""

import os
import re
import subprocess
import sys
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


def parameters(case, mode):
    args = rank.parameters(case, mode)
    args[1], args[3] = str(SWEEP[0] * M), str(SWEEP[-1] * M)
    return args + ["-f", "2"]


def parse(text, case, mode, token):
    """Reject partial launches, including a single missing validation or rank."""
    w, n, c = rank.MODES[mode]
    header = f"nThread 1 nGpus 1 minBytes {SWEEP[0] * M} maxBytes {SWEEP[-1] * M} step: 2(factor) warmup iters: {w} iters: {n} agg iters: 1 validation: {c} graph: 0"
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
    hits = 5 * len(SWEEP) if mode == "check" else 0
    require(
        sorted((t, int(i), int(h)) for t, i, h in ack)
        == [(token, i, hits) for i in range(case.ranks)],
        "receipts",
    )
    table = [r.split() for r in text.splitlines() if re.match(r"^\s*\d+\s+\d+\s+", r)]
    require(len(table) == len(SWEEP) and all(len(r) == 13 for r in table), "truncated")
    return {
        m: bench.parse_row(r, Point(case.op, case.ranks, m), c)
        for m, r in zip(SWEEP, table, strict=True)
    }


def execute(case, mode, b, token, path, code):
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
    with os.fdopen(os.memfd_create("survey"), "w+b") as log:
        fd = log.fileno()
        exe, env = rank.runtime(case, mode, b, path, f"/proc/self/fd/{fd}")
        # The benchmark inherits Open MPI's process environment and stdout. No log file on disk.
        subprocess.run([str(exe), *parameters(case, mode)], env=env, pass_fds=(fd,), check=True)
        log.seek(0)
        text = log.read().decode()
    hits = sum(rank.audit(text, Point(case.op, case.ranks, m), mode, b, path, i) for m in SWEEP)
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
    key, mode, b, digest, token, code = args
    path = staged(token)
    require(
        action == "exec" and mode in ("check", "race") and b in ("4", "16") and sha(path) == digest,
        "launch binding",
    )
    execute(CASES[key], mode, int(b), token, path, code)


if __name__ == "__main__":
    main()

"""Exec one nccl-tests process per GPU. Audit logs inside the same container."""

import gzip
import json
import os
import re
import sys

from .plan import BASE, BIN, CASES, HOSTS, NETWORK, M, environment, require, sha
from .site import identity

# warmup, iterations, validation
MODES = {"check": (2, 3, 1), "race": (10, 20, 0), "report": (10, 20, 0)}


def parameters(case, mode):
    w, n, c = MODES[mode]
    d = str(case.mib * M)
    return ["-b", d, "-e", d, "-d", "float", "-g", "1", "-w", str(w), "-n", str(n), "-c", str(c)] + (
        ["-o", "sum"] if case.op == "ar" else []
    )


def logfile(token, rank):
    require(re.fullmatch("[a-f0-9]{32}", token), "job id")
    return BASE / "logs" / f"{token}-{rank}.log"


def audit(text, case, mode, buf, xml, rank):
    require("NCCL WARN" not in text, f"rank {rank} NCCL warning")
    for marker in (
        "Connected 1 MSCCL algorithms",
        f"Parsed MSCCL Algorithm {xml} successfully.",
        f"NCCL_BUFFSIZE set by environment to {buf * M}.",
        "NCCL_IB_HCA set to " + NETWORK,
        "NCCL_PROTO set by environment to Simple",
        "Using network IB",
        f"rank {rank} nranks {case.ranks} cudaDev {rank % 8} ",
    ):
        require(marker in text, f"rank {rank} missing {marker}")
    require(
        "Init COMPLETE" in text
        and any(
            "NET/IB : Using" in line
            and "RoCE" in line
            and all(h in line for h in NETWORK.split(","))
            and "mlx5_bond_0" not in line
            for line in text.splitlines()
        ),
        f"rank {rank} network selection",
    )
    hits = text.count(f" {case.mib * M} Bytes -> Algo 2 proto 2 time ")
    if mode == "check":
        # BenchTime performs a pre-call, n timed calls, and one validation call.
        require(
            hits == 1 + MODES[mode][1] + MODES[mode][2],
            f"rank {rank}: expected in-place MSCCL/Simple on every validation-run call, got {hits}",
        )
    return hits


def compress_log(path):
    """Called only after audit on all eight local ranks. Keep the original on failure."""
    target = path.with_suffix(".log.gz")
    data = path.read_bytes()
    with gzip.open(target, "xb", compresslevel=3) as dst:
        dst.write(data)
    with gzip.open(target, "rb") as f:
        require(f.read() == data and path.read_bytes() == data, "changed audit log")
    path.unlink()


def runtime(case, mode, buf, path, log):
    exe = BIN / ("all_gather_perf" if case.op == "ag" else "all_reduce_perf")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("NCCL_", "MSCCL_", "VERICCL_", "NCCLTESTS_"))
    }
    require(env.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7") == "0,1,2,3,4,5,6,7", "GPU remapping")
    env.update(
        environment(buf),
        NCCL_NET="IB",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        VERICCL_TRACE_ENABLE="0",
        MSCCL_XML_FILES=str(path),
        NCCL_DEBUG_FILE=str(log),
        NCCL_DEBUG="TRACE" if mode == "check" else "INFO",
        NCCL_DEBUG_SUBSYS="INIT,ENV,NET,COLL" if mode == "check" else "INIT,ENV,NET",
        CUDA_CACHE_PATH=str(BASE / "cuda-cache"),
    )
    return exe, env


def main():
    action, key, mode, b, digest, token, *args = sys.argv[1:]
    case, buf = CASES[key], int(b)
    require(re.fullmatch("[0-9a-f]{64}", digest) and (0 < buf <= case.cap or buf == 16), "bad XML or buffer")
    path = BASE / "xml" / (digest + ".xml")
    require(sha(path) == digest, "worker XML hash")
    if action == "audit":
        host, *flags = args
        require(flags in ([], ["gzip"]), "audit option")
        identity(host)
        low = HOSTS[case.nodes].index(host) * 8
        rows = {}
        for i in range(low, low + 8):
            file = logfile(token, i)
            try:
                rows[i] = audit(file.read_text(), case, mode, buf, path, i)
            except ValueError:
                print("Inspect on", host, file, file=sys.stderr)
                raise
        if flags:
            for i in rows:
                compress_log(logfile(token, i))
        print(json.dumps(rows))
        return
    require(action == "exec" and mode in MODES, "unexpected mode")
    rank = int(os.environ["OMPI_COMM_WORLD_RANK"])
    require(
        int(os.environ["OMPI_COMM_WORLD_SIZE"]) == case.ranks
        and int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"]) == rank % 8,
        "rank placement",
    )
    identity(HOSTS[case.nodes][rank // 8])
    log = logfile(token, rank)
    require(not log.exists(), "log exists")
    exe, env = runtime(case, mode, buf, path, log)
    os.execve(exe, [str(exe), *parameters(case, mode)], env)


if __name__ == "__main__":
    main()

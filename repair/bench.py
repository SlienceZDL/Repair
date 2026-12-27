"""Held-out timing, separate from both VeriCCL and selection timing."""

import csv
import math
import re
import shutil
import subprocess
import uuid
from statistics import median

from .plan import (
    BASE,
    CASES,
    HOSTS,
    MPI,
    PY,
    M,
    addresses,
    mapping,
    read,
    require,
    sha,
    write,
)
from .rank import MODES
from .site import CONTROLLER, KIT, copy_to, parallel, worker

HEADER = ["group", "size_bytes", "initial(GB/s)", "final(GB/s)", "up(x)"]


def parse(text, case, mode):
    w, n, c = MODES[mode]
    d = case.mib * M
    line = " ".join(text.split())
    require(
        f"nThread 1 nGpus 1 minBytes {d} maxBytes {d} " in line
        and f"warmup iters: {w} iters: {n} agg iters: 1 validation: {c} graph: 0" in line
        and re.search(r"Out of bounds values\s*:\s*0\s+OK", line)
        and "FAILED" not in line
        and "NCCL WARN" not in line,
        "test header/summary failure",
    )
    table = [r.split() for r in text.splitlines() if re.match(r"^\s*[0-9]+\s+[0-9]+\s+", r)]
    require(len(table) == 1 and len(table[0]) == 13, "expected one nccl-tests v2.14 row")
    return parse_row(table[0], case, c)


def parse_row(row, case, c):
    d = case.mib * M
    require(
        row[:5] == [str(d), str(case.total // 4), "float", "none" if case.op == "ag" else "sum", "-1"],
        "wrong type, count or size",
    )
    for k in (8, 12):
        require(float(row[k]) == 0 if c else row[k] == "N/A", "invalid result or check mode")
    elapsed, bw, bus = map(float, row[9:12])
    require(
        all(math.isfinite(v) and v > 0 for v in (elapsed, bw, bus))
        and math.isclose(bw, d / elapsed / 1000, rel_tol=0.002, abs_tol=0.006),
        "in-place size/time/algbw",
    )
    return dict(time_us=elapsed, algbw=bw, busbw=bus, checked=bool(c))


def validate_ranks(hits, case, mode):
    expected = 1 + MODES["check"][1] + MODES["check"][2] if mode == "check" else 0
    require(
        set(hits) == set(map(str, range(case.ranks))) and all(v == expected for v in hits.values()),
        "missing rank or incorrect dispatch count",
    )


def evidence(root, case, side, buf, mode, digest, used=None):
    saved = read(root / "result.json")
    require(re.fullmatch("[a-f0-9]{32}", saved["token"]), "invalid receipt id")
    output = root / (saved["token"] + ".txt")
    identity = dict(case=case.name, side=side, buf=buf, xml=digest, mode=mode)
    require(
        saved["binding"] == identity
        and sha(output) == saved["sha"]
        and saved["values"] == parse(output.read_text(), case, mode),
        "stale benchmark",
    )
    validate_ranks(saved["ranks"], case, mode)
    if used is not None:
        require(saved["token"] not in used, "reused launch token")
        used.add(saved["token"])
    return saved["values"]["algbw"]


def mpi_command(case, rankfile, module, common):
    return [
        str(MPI / "bin/mpirun"),
        "--prefix",
        str(MPI),
        "--timeout",
        "900",
        "--bind-to",
        "none",
        "--rankfile",
        str(rankfile),
        "--mca",
        "pml",
        "ob1",
        "--mca",
        "btl",
        "tcp,self,vader",
        "--mca",
        "osc",
        "^ucx",
        "-np",
        str(case.ranks),
        "--wdir",
        str(KIT),
        "-x",
        "PYTHONPATH",
        "-x",
        "LD_LIBRARY_PATH",
        "-x",
        "PYTHONNOUSERSITE",
        str(PY),
        "-m",
        module,
        "exec",
        *common,
    ]


def launch(dest, case, folder, side, buf, mode, inventory, check, *,
           archive_logs=False, staged=None):
    from vericcl.verification.online.remote import unbound_rankfile

    from .nicxml import check_launch

    src = folder / (side + ".xml")
    check_launch(src.read_bytes(), case)
    digest = sha(src)
    identity = dict(case=case.name, side=side, buf=buf, xml=digest, mode=mode)
    receipt = dest / "result.json"
    if receipt.exists():
        return evidence(dest, case, side, buf, mode, digest)
    dest.mkdir(exist_ok=True, parents=True)
    check()
    token = uuid.uuid4().hex
    print(case.name, folder.name, side, mode, token, flush=True)
    workers = HOSTS[case.nodes]
    xml = BASE / "xml" / (digest + ".xml")
    if not xml.exists():
        shutil.copyfile(src, xml)
    require(sha(xml) == digest, "local staged XML")
    # Cache only within this controller process. Workers recheck the bytes on every launch.
    if staged is None or digest not in staged:
        parallel(lambda h: copy_to(h, xml, xml), [h for h in workers if h != CONTROLLER])
        if staged is not None:
            staged.add(digest)
    ips = addresses()
    rankfile = dest / (token + ".ranks")
    rankfile.write_bytes(
        unbound_rankfile(
            mapping(case),
            lambda h: h == ips[CONTROLLER],
            {ips[h]: inventory[h]["cores"] for h in workers},
        )
    )
    common = [case.name, mode, str(buf), digest, token]
    cmd = mpi_command(case, rankfile, "repair.rank", common)
    output = dest / (token + ".txt")
    write(dest / (token + ".json"), dict(cmd=cmd, binding=identity))
    with output.open("x") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=980)
    values = parse(output.read_text(), case, mode)
    flags = ["gzip"] if archive_logs else []
    checks = parallel(lambda h: worker(h, "rank", "audit", *common, h, *flags), workers)
    ranks = {r: n for by_host in checks.values() for r, n in by_host.items()}
    validate_ranks(ranks, case, mode)
    write(receipt, dict(binding=identity, sha=sha(output), token=token, ranks=ranks, values=values))
    return values["algbw"]


def output_csv(path, results):
    require(set(results) == set(CASES), "all 24 paired results are required")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for name, case in CASES.items():
            series = results[name]
            require(
                all(
                    len(series[s]) == 3 and all(math.isfinite(v) and v > 0 for v in series[s])
                    for s in ("initial", "final")
                ),
                "three launches per side required",
            )
            x, y = (median(series[s]) for s in ("initial", "final"))
            w.writerow([case.group, case.mib * M, str(x), str(y), f"{y / x:.2f} "])
    tmp.replace(path)

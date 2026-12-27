"""Single-controller orchestration. The trial journal and interruption marker are CSV."""

import csv
import fcntl
import hashlib
import io
import json
import os
import random
import subprocess
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime

from . import bench, site
from .plan import BASE, CASES, SIZES, M, addresses, mapping, require, sha
from .survey_data import (
    CATSHA,
    PROTOCOL,
    REPEATS,
    buffer,
    catalog,
    codes,
    excluded,
    read_csv,
    save,
    validate,
    verify,
    xml,
)
from .survey_worker import SWEEP, anonymous_file, machines, parse, staged
from .targets import decimal

ACTIVE = BASE / "survey-active.csv"
JOURNAL = "launches.csv"


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def utc():
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def exclusive(recovery=False):
    site.controller(survey=recovery)
    with (BASE / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(
            not (BASE / "in-progress.json").exists() and ACTIVE.exists() == recovery,
            "another operation interrupted or no recovery needed",
        )
        yield


def configuration(root, profile, both, *, latency_index=None, fixed_mib=None):
    cfg = {
        "session": root.name,
        "protocol": PROTOCOL,
        "index": CATSHA,
        "buffers": profile,
        "orders": "both" if both else "once",
        "repeats": str(REPEATS),
        "manifest": site.check_files(),
        "kit": site.read(BASE / "manifest.json")["kit"],
        "reference": site.sha(site.KIT / "references/A100-Algbw.md"),
    }
    if latency_index:
        cfg.update(protocol="latency-v1", index=latency_index, fixed_mib=str(fixed_mib or ""))
    p = root / "config.csv"
    if p.exists():
        require(read_csv(p) == [cfg], "session, protocol, buffers, or installation changed")
    else:
        root.mkdir()
        save(p, [cfg])
    return cfg


def bind(root, inventory):
    """Pin a physical machine globally, even across pairs and separate availability windows."""
    p = root / "hosts.csv"
    rows = {r["host"]: r for r in read_csv(p)} if p.exists() else {}
    for host, info in inventory.items():
        fields = ("ip", "ids", "boot_id", "driver", "cores", "manifest", "bonds", "rdma")
        r = {
            "host": host,
            "driver": info["driver"],
            "allocation": digest(info["ids"]),
            "environment": digest({k: info[k] for k in fields}),
        }
        require(rows.setdefault(host, r) == r, "hardware or deployment changed on " + host)
    require(len({r["allocation"] for r in rows.values()}) == len(rows), "aliased machines")
    save(p, rows.values())
    return rows


def sizes_for(config, default=SWEEP):
    if not config.get("fixed_mib"):
        return default
    m = int(config["fixed_mib"])
    require(config["protocol"] == "latency-v1" and m in SIZES, "unexpected fixed size")
    return (m,)


def journal(root, config, *, items=None):
    path = root / JOURNAL
    data = {}
    if not path.exists():
        return data
    hosts = {r["host"]: r for r in read_csv(root / "hosts.csv")}
    seen = set()
    for row in read_csv(path):
        ident, code = row["id"], row["placement"]
        item = (items if items is not None else catalog())[ident]
        check = row.pop("checksum")
        require(
            row["token"] not in seen
            and check == digest(row)
            and row["config"] == digest(config)
            and row["env"] == digest([hosts[h] for h in machines(code)])
            and row["sha256"] == item["sha256"]
            and not excluded(item)
            and code in codes(item["group"], config["orders"] == "both")
            and int(row["buffer"]) == buffer(item["group"], config["buffers"]),
            "invalid trial receipt",
        )
        seen.add(row["token"])
        acc = data.setdefault((ident, code), [])
        rounds = sum(r["status"] == "OK" for r in acc)
        require(
            rounds <= REPEATS and int(row["round"]) == rounds,
            "duplicate trial or missing validation",
        )
        if row["status"] == "OK":
            for m in sizes_for(config):
                bw, t, _bus = (decimal(row[f"{k}{m}"]) for k in ("bw", "us", "bus"))
                require(
                    abs(float(bw) - m * M / float(t) / 1000) <= max(0.006, 0.0021 * float(bw)),
                    "trial timing",
                )
                if config.get("protocol") == "latency-v1":
                    oop, ot = decimal(row[f"oop{m}"]), decimal(row[f"oop_us{m}"])
                    require(
                        abs(float(oop) - m * M / float(ot) / 1000)
                        <= max(0.006, 0.0021 * float(oop)),
                        "out-of-place timing",
                    )
        acc.append(row)
    return data


def append(root, row):
    p = root / JOURNAL
    row = {k: str(v) for k, v in row.items()}
    row["checksum"] = digest(row)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(row), lineterminator="\n")
    if not p.exists():
        writer.writeheader()
    writer.writerow(row)
    with p.open("ab", buffering=0) as f:
        payload = output.getvalue().encode()
        require(f.write(payload) == len(payload), "short write")
        os.fsync(f.fileno())
    del row["checksum"]
    return row


def cleanup(marker):
    for h in machines(marker["placement"]):
        if h != site.CONTROLLER:
            require(
                site.worker(h, "survey_worker", "clean", h, marker["token"], marker["sha256"]),
                "worker cleanup",
            )
    p = staged(marker["token"])
    if p.exists():
        require(not p.is_symlink() and sha(p) == marker["sha256"], "changed controller XML")
        p.unlink()
    ACTIVE.unlink()


def recover(root, *, items=None):
    with exclusive(True):
        (marker,) = read_csv(ACTIVE)
        item = (items if items is not None else catalog())[marker["id"]]
        code = marker["placement"]
        require(
            root.name == marker["session"]
            and item["sha256"] == marker["sha256"]
            and code in codes(item["group"], True),
            "recovery binding",
        )
        staged(marker["token"])
        current = site.ready(len(code), full=True, hosts=machines(code), survey=True)
        # A reboot may prevent further measurements in the session, but it must
        # not prevent removal of our exact transient input on the same machines.
        previous = {row["host"]: row for row in read_csv(root / "hosts.csv")}
        require(
            all(digest(v["ids"]) == previous[h]["allocation"] for h, v in current.items()),
            "recovery requires the original GPU allocation",
        )
        cleanup(marker)
        print("Recovered", root.name, code, marker["id"])


def mpi(case, code, inventory, common):
    from vericcl.verification.online.remote import unbound_rankfile

    ips = addresses()
    hosts = machines(code)
    content = unbound_rankfile(
        mapping(case, hosts),
        lambda ip: ip == ips[site.CONTROLLER],
        {ips[h]: inventory[h]["cores"] for h in hosts},
    )
    # Linux mpirun reads its own rankfile on the controller, including remote-only placements.
    fd = anonymous_file("ranks")
    try:
        os.write(fd, content)
        os.lseek(fd, 0, os.SEEK_SET)
        cmd = bench.mpi_command(
            case, f"/proc/{os.getpid()}/fd/{fd}", "repair.survey_worker", common
        )
        return subprocess.run(
            cmd,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=980,
        )
    finally:
        os.close(fd)


def attempt(root, cfg, item, code, inventory, bindings, round_no):
    token = uuid.uuid4().hex
    sizes = sizes_for(cfg)
    fixed = len(sizes) == 1
    case = CASES[item["group"] + "-" + str(sizes[0])]
    b = buffer(case.group, cfg["buffers"])
    mode = "check" if not round_no else "race"
    hosts = machines(code)
    active = site.ready(case.nodes, hosts=hosts)
    require(all(active[h]["ids"] == inventory[h]["ids"] for h in hosts), "GPU allocation changed")
    now = time.monotonic()
    msg = {
        "session": root.name,
        "id": item["id"],
        "placement": code,
        "token": token,
        "sha256": item["sha256"],
    }
    p = staged(token)
    raw = xml(item)
    validate(item, raw)
    require(not excluded(item) and not p.exists() and not ACTIVE.exists(), "blocked launch")
    save(ACTIVE, [msg])
    row = dict(
        **msg,
        config=digest(cfg),
        env=digest([bindings[h] for h in hosts]),
        buffer=b,
        round=round_no,
        utc=utc(),
        status="STAGE",
        seconds="",
        output_sha="",
    )
    values = {}
    print(
        row["utc"], code, item["id"], item["name"], f"B{b} {mode} {round_no}/{REPEATS}", flush=True
    )
    try:
        with p.open("xb") as f:
            f.write(raw)
        site.parallel(lambda h: site.copy_to(h, p, p), [h for h in hosts if h != site.CONTROLLER])
        row["status"] = "MPI"
        args = [case.name, mode, str(b), item["sha256"], token, code]
        if fixed:
            args.append("fixed")
        proc = mpi(case, code, inventory, args)
        row["output_sha"] = hashlib.sha256(proc.stdout.encode()).hexdigest()
        if proc.returncode:
            row["status"] = f"MPI_{proc.returncode}"
            # Only local console diagnostics. Never export raw MPI output.
            print(proc.stdout[-1600:], flush=True)
            raise RuntimeError("MPI failed. Inspect containers before recovery.")
        row["status"] = "AUDIT"
        try:
            if cfg.get("protocol") == "latency-v1":
                values = parse(proc.stdout, case, mode, token, paired=True, fixed=fixed)
            else:
                values = parse(proc.stdout, case, mode, token)
        except ValueError as err:
            print(str(err), proc.stdout[-1000:], flush=True)
            raise
        row["status"] = "OK"
    finally:
        row["seconds"] = round(time.monotonic() - now, 3)
        for m in sizes:
            for prefix, k in (("bw", "algbw"), ("us", "time_us"), ("bus", "busbw")):
                row[f"{prefix}{m}"] = values[m][k] if values else ""
            if cfg.get("protocol") == "latency-v1":
                for k in ("oop", "oop_us"):
                    row[f"{k}{m}"] = values[m][k] if values else ""
        receipt = append(root, row)
        if row["status"] in ("OK", "AUDIT"):
            cleanup(msg)
    return receipt


def work(rows, groups, both, allowed, family, data, retry, *, placements=None):
    """Interleave placements. Vary the XML order across groups of machines, not by observed score."""
    streams = []
    for g in groups:
        for code in codes(g, both):
            if placements is not None and code not in placements:
                continue
            if not set(code) <= set(allowed):
                continue
            batches = [[], []]
            for r in rows:
                if r["group"] != g or excluded(r) or not includes(r, family):
                    continue
                history = data.get((r["id"], code), [])
                if history and history[-1]["status"] != "OK" and not retry:
                    continue
                completed = sum(rec["status"] == "OK" for rec in history)
                if completed <= REPEATS:
                    batches[int(r["id"][0] == "V")].append((r, code, completed))
            rng = random.Random(PROTOCOL + g + code)
            for q in batches:
                rng.shuffle(q)
            # Distribute the less numerous family throughout the queue.
            batch = sorted(
                [(k / len(q), j, job) for j, q in enumerate(batches) for k, job in enumerate(q)]
            )
            streams.append([t[2] for t in batch])
    for i in range(max(map(len, streams), default=0)):
        for stream in streams:
            if i < len(stream):
                yield stream[i]


def includes(r, family):
    return (
        family == "all"
        or (family == "focus" and (r["id"][0] == "S" or r["seven"] == "1"))
        or (family in ("syccl", "vericcl") and r["id"][0] == family.upper()[0])
    )


def run(root, args, *, latency=None):
    with exclusive():
        if latency is None:
            rows = verify()
            cfg = configuration(root, args.buffers, args.both)
            data = journal(root, cfg)
            todo = list(
                work(
                    rows,
                    args.groups,
                    args.both,
                    args.available,
                    args.family,
                    data,
                    args.retry_failed,
                )
            )
        else:
            items, index, active, placements = latency
            cfg = configuration(
                root, args.buffers, args.both, latency_index=index, fixed_mib=args.fixed_mib
            )
            data = journal(root, cfg, items=items)
            todo = list(
                work(
                    active,
                    args.groups,
                    args.both,
                    args.available,
                    "all",
                    data,
                    args.retry_failed,
                    placements=placements,
                )
            )
        ready_codes = set()
        bound_hosts = {}
        busy = set()
        inventory = {}
        done = 0
        print(len(todo), "pending XML placements in this window", flush=True)
        for item, code, completed in todo:
            hosts = machines(code)
            if set(hosts) & busy:
                continue
            time.sleep(1.2)
            state = site.parallel(lambda h: site.worker(h, "site", "available", h), hosts)
            for h, reply in state.items():
                if reply is None:
                    busy.add(h)
                    print("BUSY", h, "deferred for this invocation", flush=True)
            if set(hosts) & busy:
                continue
            if code not in ready_codes:
                info = site.ready(len(code), True, hosts=hosts)
                bound_hosts[code] = bind(root, info)
                site.mpi_test(len(code), info, hosts)
                inventory.update(info)
                ready_codes.add(code)
            for n in range(completed, REPEATS + 1):
                receipt = attempt(root, cfg, item, code, inventory, bound_hosts[code], n)
                data.setdefault((item["id"], code), []).append(receipt)
            done += 1
            if args.limit and done >= args.limit:
                break
        print(done, "completed this invocation. Deferred placements remain pending.", flush=True)
        return cfg, data

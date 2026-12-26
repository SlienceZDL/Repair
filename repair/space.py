"""Inspect and compact one closed experiment inside its authorized containers."""

import argparse
import fcntl
import json
import os
import re
import sys
from pathlib import Path

from . import site
from .archive import LAUNCH, SCHEDULE, SESSION, archive
from .plan import BASE, CASES, HOSTS, read, require

ACTIONS = ("inspect", "pack", "verify", "restore")


def locate(relative):
    parts = Path(relative).parts
    require(
        len(parts) in (8, 9)
        and parts[0] == "runs"
        and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,31}", parts[1]),
        "invalid run path",
    )
    if len(parts) == 9 and parts[3] == "events":
        require(
            re.fullmatch("nic-[A-Za-z0-9][A-Za-z0-9_-]{0,27}", parts[1])
            and parts[2] in ("fastest", "strict", "first"),
            "invalid repair policy",
        )
        # Check the same event suffix as a direct solve. Keep the actual root for packing.
        parts = parts[:2] + parts[3:]
    require(parts[3] in CASES, "unknown run workload")
    case = CASES[parts[3]]
    if len(parts) == 9:
        # Old deployments allowed small-message trials with the same shapes
        # as 64 MiB. Keep them readable for archival, never for reuse.
        names = {t.name for c in (case, CASES[case.group + "-64"]) for t in c.trials("extended")}
        require(
            parts[2] == "cases"
            and parts[4] in names
            and parts[5:8] == ("examples", "solve", "output")
            and re.fullmatch("s[0-9a-f]{14}", parts[-1]),
            "expected one solve run",
        )
    else:
        require(
            parts[2] == "events"
            and case.mib == 64
            and parts[4:7] == ("examples", "heat", "output")
            and re.fullmatch("r[0-9a-f]{14}", parts[-1]),
            "expected one heat run",
        )
    root = BASE / relative
    require(root.resolve() == root and root.is_dir(), "missing run or unsafe path")
    return root, case


def closed(root):
    run = read(root / "run.json")
    task = run["task_id"]
    summary = read(root / "run-summary.json")
    require(
        re.fullmatch("[0-9a-f]{32}", task)
        and run["root"] == str(root)
        and run["case_id"] == root.parent.parent.name
        and summary["task_id"] == task
        and summary["run_id"] == run["run_id"] == root.name
        and summary["stop_reason"] != "cleanup_unconfirmed",
        "not a closed run",
    )
    with (root / "events.jsonl").open("rb") as stream:
        last = None
        for line in stream:
            last = line
        event = json.loads(last or b"{}")
        require(
            event.get("kind") == "run_finalized"
            and event["task_id"] == task
            and event["run_id"] == root.name,
            "missing final event",
        )
    if run["case_id"] == "solve":
        state = read(root / "reports/calibration-resource-state.json")
        require(
            state.get("active_jobs") == []
            and all(
                state.get(k) is True for k in ("cleanup_confirmed", "safe_to_continue", "gpu_released")
            ),
            "calibration not released",
        )
    ownership = root / "live/native-resource-ownership.json"
    require(not ownership.exists() or read(ownership).get("quarantined") == [], "quarantined devices")
    return task


def check_launches(root, task, host=None):
    for pattern, expr in (
        ("models/probe-sessions/round-*", SESSION),
        ("jobs/schedule-*", SCHEDULE),
        ("models/probes/*/attempt-*/round-*/launch-*", LAUNCH),
    ):
        for folder in root.glob(pattern):
            require(
                folder.resolve() == folder and re.fullmatch(expr, folder.relative_to(root).as_posix()),
                "unrecognized launch directory",
            )
            if host is None:
                status = read(folder / "launch-result.json")
                require(
                    status.get("cleanup_confirmed") is True and status.get("gpu_released") is True,
                    f"unreleased launch {folder.name}",
                )
                continue
            launch = read(folder / "launch.json")
            require(
                launch["root"] == str(folder) and launch["task_id"] == task,
                "worker launch does not belong to the closed task",
            )
            ranks = {m["rank"] for m in launch["job"]["rank_map"] if m["host"] == host}
            require(ranks and all(type(i) is int and i >= 0 for i in ranks), "worker rank mismatch")
            for rank in ranks:
                folder_rank = folder / "ranks" / str(rank)
                receipts = [
                    read(p)
                    for p in (
                        folder_rank / "rank-result.json",
                        folder_rank / "cleanup-reconciliation.json",
                    )
                    if p.is_file()
                ]
                require(
                    any(
                        r.get("rank") == rank
                        and r.get("gpu_released") is True
                        and r.get("cleanup_complete") is True
                        for r in receipts
                    ),
                    f"worker rank {rank} missing release",
                )


def apply(action, relative, workers):
    root, case = locate(relative)
    task = closed(root)
    if action in ("pack", "restore"):
        check_launches(root, task)
    result = {site.CONTROLLER: archive(root, task, action)}
    if workers:
        for host in HOSTS[case.nodes]:
            if host != site.CONTROLLER:
                result[host] = site.worker(
                    host, "space", "local", host, action, relative, task, timeout=86400
                )
    return result


def after_run(ctx):
    if os.getenv("REPAIR_ON_SITE") == "1":
        require(ctx.finalized and not ctx.active_jobs, "work in progress")
        relative = ctx.root.relative_to(BASE).as_posix()
        print("archive", relative, apply("pack", relative, True), flush=True)


def main():
    if sys.argv[1:2] == ["local"]:
        host, action, relative, task = sys.argv[2:]
        require(
            host != site.CONTROLLER and action in ACTIONS and re.fullmatch("[0-9a-f]{32}", task),
            "bad worker request",
        )
        ip = site.identity(host)
        root, case = locate(relative)
        require(host in HOSTS[case.nodes] and not (root / "run.json").exists(), "unexpected worker")
        check_launches(root, task, ip)
        print(json.dumps(archive(root, task, action)))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=ACTIONS + ("fits",))
    parser.add_argument("run", help="one path under /root/repair-a100/runs")
    parser.add_argument("--workers", action="store_true", help="also process worker-local raw copies")
    args = parser.parse_args()
    site.controller(maintenance=True)
    p = Path(args.run)
    relative = p.relative_to(BASE).as_posix() if p.is_absolute() else str(p)
    with (BASE / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "fits":
            from .diagnosis import diagnose

            root, _ = locate(relative)
            closed(root)
            diagnose(root)
            return
        if args.action in ("pack", "restore"):
            require(
                not (BASE / "in-progress.json").exists(), "inspect the prior run and its release first"
            )
        print(json.dumps(apply(args.action, relative, args.workers), indent=2))


if __name__ == "__main__":
    main()

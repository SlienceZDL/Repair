"""Compare native initial and final XMLs with the same-size SyCCL column using fixed buffers."""

import argparse
import csv
import fcntl
import re
from functools import lru_cache
from statistics import median

from . import bench, site, targets
from .binding import bind
from .nic import Experiment, FORMAL_ROUNDS, buffers
from .nic_catalog import RAIL_INDEX, RAIL_SHA, RAIL_SOURCE, rail, rail_bytes, rail_rows
from .nicxml import MAX_TBS, check_launch, geometry
from .plan import BASE, CASES, PIN, addresses, require, sha
from .selection import RACE_ROUNDS, group_cases

REFERENCE_SHA = "f2e601c55211c6ac1d2f72f73b6b0354c789ea1145ebb3b95638791df75a2d63"
STRUCTURE_SHA = "75f060549e777f6973fe218852a7a491876e9daae55e0ba467cc96a5168d1dcb"
PROTOCOL = "VeriCCL-direct-rail-v1"


@lru_cache(maxsize=1)
def matching_queues():
    """Static ordering hints only, never used to decide the winner."""
    path = targets.BUNDLED.with_name("rail-structure.csv")
    require(sha(path) == STRUCTURE_SHA, "changed queue comparison")
    with path.open() as src:
        return frozenset(
            r["closest_same_chunks"]
            for r in csv.DictReader(src)
            if all(r[k] == "True" for k in ("divides_six_fp32", "fits_108", "power_of_two_width"))
            and r["exact_inter_queue_fraction"] == "1.0"
            and (r["group"].startswith("ar-") or r["exact_queue_fraction"] == "1.0")
        )


def references():
    require(sha(targets.BUNDLED) == REFERENCE_SHA, "A100-Algbw.md changed")
    text = targets.BUNDLED.read_text(encoding="utf-8-sig")
    return {k: targets.extract(text, k + " algbw") for k in ("SyCCL", "NCCL")}


def at_least(value, goal):
    return targets.decimal(value) >= targets.decimal(goal)


def lineup(c):
    """Prefer same-size solves; never exclude an eligible XML from a different size."""
    items = rail()["items"]
    by_name = {}
    for r in rail_rows():
        if CASES[r["case"]].group != c.group:
            continue
        for side in ("initial", "final"):
            n = r[side]
            priority = (
                r["case"] != c.name,
                side != "initial" if r["adopted"] == "0" else side != "final",
                r["job"],
            )
            if n not in by_name or priority < by_name[n][0]:
                by_name[n] = (
                    priority,
                    dict(
                        name=n,
                        job=r["job"],
                        side=side,
                        source=r["case"],
                        strategy=r["strategy"],
                        adopted=int(r["adopted"]),
                    ),
                )

    def order(n):
        item = items[n]
        k = item["chunks"] // (8 if c.op == "ar" else c.ranks)
        # Static ordering only. Try a compact wave on small inputs before deep tiling.
        if c.op == "ag":
            pref = (1 if c.nodes == 4 else 2) if c.mib == 4 else (4 if c.mib <= 64 else 8)
        else:
            pref = c.nodes if c.mib <= 16 else (2 * c.nodes if c.mib <= 256 else 16)
        # Avoid leading with an extra local hop at equal partition and width.
        return (
            by_name[n][0][0],
            abs(k.bit_length() - pref.bit_length()),
            (4, 2, 8, 1).index(item["channels"]),
            by_name[n][1]["strategy"] == "balanced",
            item["max_tbs"],
            n,
        )

    expect = {n for n, item in items.items() if item["group"] == c.group}
    require(set(by_name) == expect and by_name, "incomplete job references")
    # Try one compact candidate and the structurally matched alternatives
    # before exploring the rest. Always keep the whole group available.
    ranked = sorted(by_name, key=order)
    front = [ranked[0], *[n for n in ranked[1:] if n in matching_queues()]]
    return [by_name[n][1] for n in front + [k for k in ranked if k not in front]]


def stage(c, b, desc, dest=None):
    name = desc["name"]
    item = rail()["items"][name]
    raw = rail_bytes(name)
    require(b in (4, 16) and item["group"] == c.group, "wrong fixed buffer or group")
    shape = geometry(raw, c, b)
    require(
        check_launch(raw, c) == item["max_tbs"]
        and all(shape[k] == item[k] for k in ("channels", "chunks")),
        "XML metadata",
    )
    if dest is not None:
        path = dest / item["path"]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(raw)
            tmp.replace(path)
        require(sha(path) == item["sha256"], "changed staged XML")
    return dict(**desc, **shape, sha256=item["sha256"], max_tbs=item["max_tbs"])


def choose(options, goal, measure, first):
    rows = []
    for desc in options:
        values = measure(desc)
        require(len(values) == RACE_ROUNDS, "missing screen launches")
        y = median(values)
        rows.append(dict(**desc, screen=y, samples=values))
        if first and at_least(y, goal):
            break
    return rows, max(rows, key=lambda r: r["screen"])


def write_csv(path, rows):
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


class RailExperiment(Experiment):
    protocol = PROTOCOL

    def __init__(self, folder, profile, first):
        super().__init__(folder, profile, references())
        self.first = first

    def freeze(self):
        bind(
            self.folder / "config.json",
            dict(
                protocol=PROTOCOL,
                source=RAIL_SOURCE,
                runtime=PIN,
                archive=RAIL_SHA,
                index=RAIL_INDEX,
                reference=REFERENCE_SHA,
                structure=STRUCTURE_SHA,
                buffers=self.profile,
                early_stop=self.first,
                max_tbs=MAX_TBS,
                manifest=sha(BASE / "manifest.json"),
                addresses=addresses(),
                screen=RACE_ROUNDS,
                report=FORMAL_ROUNDS,
            ),
        )

    def collect(self, c, b, item, phase, launch, used):
        name, d = item["name"], item["sha256"]
        root = self.root(c) / phase / name
        folder = self.raw / c.group
        require(sha(folder / (name + ".xml")) == d, "staged input changed")
        series = [("check", "check")]
        if phase == "screen":
            series += [("race", str(i)) for i in range(RACE_ROUNDS)]
        else:
            series += [("report", str(i)) for i in range(FORMAL_ROUNDS)]
        marker = root / "complete.json"
        locked = (
            self.root(c) / ("selection.json" if phase == "screen" else "result.json")
        ).exists()
        require(marker.is_file() or (launch and not locked), "missing launch record")
        sealed = marker.is_file()
        results, receipts = [], {}
        for mode, label in series:
            dest = root / label
            if not (dest / "result.json").is_file():
                require(launch and not sealed, "incomplete frozen evidence")
                self.run_one(dest, c, folder, name, b, mode)
            value = bench.evidence(dest, c, name, b, mode, d, used)
            receipts[label] = sha(dest / "result.json")
            if mode != "check":
                results.append(value)
        bind(marker, receipts)
        return results

    def evaluate(self, c, launch, used):
        b = buffers(c, self.profile)[0]
        point = self.root(c)
        if (point / "result.json").exists() or (point / "formal").exists():
            require((point / "selection.json").is_file(), "missing locked selection")
        sy, nccl = (self.reference[k][c.name] for k in ("SyCCL", "NCCL"))
        options = [stage(c, b, desc, self.raw if launch else None) for desc in lineup(c)]

        def measure(item):
            return self.collect(c, b, item, "screen", launch, used)

        rows, locked = choose(options, sy, measure, self.first)
        selection = point / "selection.json"
        require(launch or selection.is_file(), "missing locked selection")
        bind(selection, dict(goal=sy, buffer_mib=b, examined=rows, chosen=locked))
        # Screening never consumes these independent launches or replaces a failed holdout.
        values = self.collect(c, b, locked, "formal", launch, used)
        y = median(values)
        row = dict(
            case=c.name,
            buffer_mib=b,
            tested=len(rows),
            available=len(options),
            **{k: v for k, v in locked.items() if k != "samples"},
            report_1=values[0],
            report_2=values[1],
            report_3=values[2],
            in_place_algbw_GBs=y,
            SyCCL_GBs=sy,
            NCCL_GBs=nccl,
            gap_GBs=round(y - float(sy), 3),
            pass_SyCCL=at_least(y, sy),
            above_table_NCCL=targets.decimal(y) > targets.decimal(nccl),
        )
        receipt = point / "result.json"
        require(launch or receipt.is_file(), "missing holdout result")
        bind(receipt, dict(row=row, selection_sha=sha(selection)))
        if launch:
            write_csv(point / "ranking.csv", sorted(rows, key=lambda r: -r["screen"]))
        print(
            c.name,
            locked["name"],
            locked["side"],
            "B",
            b,
            "GB/s",
            y,
            "SyCCL",
            sy,
            "PASS" if row["pass_SyCCL"] else "MISS",
            flush=True,
        )
        return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "run", "audit"))
    p.add_argument("--session", default="direct01")
    p.add_argument("--buffers", choices=("cap", "4", "16"), default="cap")
    p.add_argument("--early-stop", action="store_true", help="lock first screening median >= SyCCL")
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--group", choices=targets.GROUPS)
    scope.add_argument("--case", choices=CASES)
    a = p.parse_args()
    require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,27}", a.session), "invalid session")
    groups = [a.group] if a.group else targets.GROUPS
    cases = [CASES[a.case]] if a.case else [c for g in groups for c in group_cases(g)]
    exp = RailExperiment(BASE / "runs" / ("rail-" + a.session), a.buffers, a.early_stop)
    if a.action == "plan":
        total = 0
        for c in cases:
            b = buffers(c, a.buffers)[0]
            options = [stage(c, b, d) for d in lineup(c)]
            total += len(options) * (1 + RACE_ROUNDS) + 1 + FORMAL_ROUNDS
            print(
                c.name,
                "B_MiB",
                b,
                "SyCCL_GBs",
                exp.reference["SyCCL"][c.name],
                "XML",
                len(options),
                "max_TB",
                max(d["max_tbs"] for d in options),
                "first",
                options[0]["name"],
            )
        print("maximum mpirun launches", total)
        return
    site.controller()
    with (BASE / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (BASE / "in-progress.json").exists(), "inspect interrupted run first")
        site.check_files()
        run = a.action == "run"
        require(run or (exp.folder / "config.json").exists(), "run the experiment first")
        exp.freeze()
        used, rows = set(), []
        for c in cases:
            if run:
                exp.perform(c, "rail", lambda: rows.append(exp.evaluate(c, True, used)))
            else:
                rows.append(exp.evaluate(c, False, used))
        dest = exp.folder / ((a.case or a.group or "all") + ".csv")
        write_csv(dest, rows)
        missed = [row["case"] for row in rows if not row["pass_SyCCL"]]
        print(dest, "measured", len(rows), "missed", missed)
        if missed:
            raise SystemExit(2)


if __name__ == "__main__":
    main()

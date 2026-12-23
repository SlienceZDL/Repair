"""Controller. All on-site work stays under /root/repair-a100."""

import argparse
import csv
import fcntl
import re
import shutil
from statistics import mean, median, pstdev

from . import bench, site
from .plan import (
    BASE,
    CASES,
    PIN,
    PROFILES,
    M,
    addresses,
    documents,
    read,
    require,
    sha,
    write,
)

SIDES = ("initial", "final")
PHASES = ("solve", "select", "bench", "heat")


def bind(path, record):
    if path.exists():
        require(read(path) == record, f"frozen evidence changed at {path}")
    else:
        write(path, record)


def cases_for(args):
    subset = [c for c in CASES.values() if not args.nodes or args.nodes == c.nodes]
    if args.case:
        subset = [c for c in subset if c.name in args.case]
        require(len(subset) == len(set(args.case)), "case and nodes conflict")
    return subset


def freeze(folder, profile):
    bind(
        folder / "config.json",
        dict(profile=profile, revision=PIN, hosts=addresses(), manifest=sha(BASE / "manifest.json")),
    )


class Task:
    def __init__(self, session, case, profile, inventory):
        self.session, self.c, self.profile, self.inventory = session, case, profile, inventory
        self.dir = session / "cases" / case.name
        self.trials = {f"b{b}-k{k}": (b, k) for b, k in case.trials(profile)}
        self.select_path = self.dir / "selected" / "selection.json"

    def check(self):
        snapshot = site.ready(self.c.nodes)
        require(all(snapshot[h]["ids"] == v["ids"] for h, v in self.inventory.items()), "changed GPUs")

    def pair(self, name):
        from .solve import pair

        return pair(self.dir / name, self.c, *self.trials[name], self.profile == "pilot")

    def solve(self):
        from .solve import solve

        for name, (b, k) in self.trials.items():
            if not (self.dir / name / "pair.json").exists():
                self.check()
            solve(self.dir / name, self.c, b, k, self.profile == "pilot")

    def time(self, base, name, side, mode):
        return bench.launch(
            self.dir / base / name / side,
            self.c,
            self.dir / name,
            side,
            self.trials[name][0],
            mode,
            self.inventory,
            self.check,
        )

    def select(self):
        pairs = {n: self.pair(n) for n in self.trials}
        order = list(pairs)
        scores = {name: [] for name in order}
        controls = {name: [] for name in order}
        for name in order:
            for side in SIDES:
                self.time("qualify", name, side, "check")
        for i in range(3):
            for name in order if i % 2 == 0 else order[::-1]:
                for side in SIDES if i % 2 == 0 else SIDES[::-1]:
                    score = self.time(f"race-{i}", name, side, "race")
                    (controls if side == "initial" else scores)[name].append(score)
        winner = max(order, key=lambda n: median(scores[n]))
        fastest_initial = max(order, key=lambda n: median(controls[n]))
        choice = pairs[winner]
        record = dict(
            winner=winner,
            scores=scores,
            controls=controls,
            fastest_initial=fastest_initial,
            below_best_initial=median(scores[winner]) < median(controls[fastest_initial]),
            medians={n: median(v) for n, v in scores.items()},
            pair_sha={n: sha(self.dir / n / "pair.json") for n in order},
            buffer_bytes=choice["buf"] * M,
            changed=choice["changed"],
            sides=choice["sides"],
        )
        self.select_path.parent.mkdir(exist_ok=True, parents=True)
        for side in SIDES:
            for ext in (".xml", ".sidecar.json"):
                target = self.select_path.parent / (side + ext)
                source = self.dir / winner / target.name
                if not target.exists():
                    shutil.copyfile(source, target)
                require(sha(target) == sha(source), "selection files changed")
        bind(self.select_path, record)
        print(self.c.name, winner, record["medians"], "changed", choice["changed"], flush=True)
        if record["below_best_initial"]:
            print(
                "WARNING: strongest initial control was faster. Inspect", self.select_path, flush=True
            )

    def selected(self):
        info = read(self.select_path)
        name = info["winner"]
        require(
            set(info["pair_sha"]) == set(self.trials)
            and all(info["pair_sha"][n] == sha(self.dir / n / "pair.json") for n in self.trials),
            "selection input changed",
        )
        require(max(self.trials, key=lambda n: median(info["scores"][n])) == name, "incorrect winner")
        pair = self.pair(name)
        require(
            info["sides"] == pair["sides"] and info["buffer_bytes"] == pair["buf"] * M, "winner changed"
        )
        for side in SIDES:
            for ext in (".xml", ".sidecar.json"):
                target = self.select_path.parent / (side + ext)
                require(
                    sha(target) == sha(self.dir / name / target.name), "selected XML/sidecar changed"
                )
        return name, pair

    def verify_selection(self):
        info = read(self.select_path)
        for name in self.trials:
            pair = self.pair(name)
            for side, field in (("initial", "controls"), ("final", "scores")):
                digest = pair["sides"][side]["xml"]
                bench.evidence(
                    self.dir / "qualify" / name / side, self.c, side, pair["buf"], "check", digest
                )
                observed = [
                    bench.evidence(
                        self.dir / f"race-{ix}" / name / side, self.c, side, pair["buf"], "race", digest
                    )
                    for ix in range(3)
                ]
                require(observed == info[field][name], "selection timing mismatch")

    def bench(self):
        name, pair = self.selected()
        data = {side: [] for side in SIDES}
        for side in SIDES:
            self.time("formal/check", name, side, "check")
        for i in range(3):
            for side in SIDES if i % 2 == 0 else SIDES[::-1]:
                data[side].append(self.time(f"formal/{i}", name, side, "report"))
        stats = {
            s: dict(median=median(v), low=min(v), high=max(v), cv=pstdev(v) / mean(v))
            for s, v in data.items()
        }
        bind(self.dir / "result.json", dict(selected=sha(self.select_path), values=data, stats=stats))
        print(self.c.name, stats, flush=True)

    def heat(self):
        if self.c.mib == 64:
            from .heat import generate

            name, pair = self.selected()
            generate(self.session, self.c, self.dir / name, pair["buf"], self.check)


def export(folder, profile):
    require(profile != "pilot", "pilot is for commissioning only")
    rows, outputs = [], {}
    for c in CASES.values():
        task = Task(folder, c, profile, {})
        name, pair = task.selected()
        task.verify_selection()
        result = read(task.dir / "result.json")
        require(result["selected"] == sha(task.select_path), "report/selection mismatch")
        # Revalidate all reported stdout hashes and ranks, without launching new jobs.
        for side in SIDES:
            for ix in ("check", "0", "1", "2"):
                root = task.dir / "formal" / ix / name / side
                mode = "check" if ix == "check" else "report"
                measured = bench.evidence(root, c, side, pair["buf"], mode, pair["sides"][side]["xml"])
                if ix != "check":
                    require(measured == result["values"][side][int(ix)], "timing mismatch")
            item = pair["sides"][side]
            measured = median(result["values"][side])
            rows.append(
                [
                    c.group,
                    c.mib * M,
                    name,
                    side,
                    pair["buf"] * M,
                    item["channels"],
                    item["chunks"],
                    item["step_bytes"],
                    item["passes"],
                    item["xml"],
                    pair["changed"],
                    pair["rounds"],
                    item["model_us"],
                    measured,
                    item["coverage"],
                    item["unmeasured_modes"],
                ]
            )
        outputs[c.name] = result["values"]
        if c.mib == 64:
            from .plot import load

            path = folder / "热图" / f"{c.nodes}x8-{c.op.upper()}.csv"
            event = folder / "events" / c.name
            meta = read(event / "audit.json")
            require(sha(path) == meta["csv_sha"] and meta["model"] == pair["model"], "heatmap mismatch")
            for side in SIDES:
                idx = meta["captures"][side]["chosen"]
                require(
                    read(event / f"{side}-{idx}.json")["uuid"] == pair["sides"][side]["xml"], "heat XML"
                )
            load(path)
    report = folder / "修复" / "修复前后algbw.csv"
    bench.output_csv(report, outputs)
    with (folder / "selection.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "group size_bytes trial phase NCCL_BUFFSIZE channels chunks step_bytes passes xml_sha256 changed rounds model_us algbw_GBs coverage missing_modes".split()
        )
        w.writerows(rows)
    print(report, "24 rows", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "preflight", "all", "status", "export", *PHASES))
    p.add_argument("--session", default="main")
    p.add_argument("--profile", choices=PROFILES, default="wide")
    p.add_argument("--nodes", type=int, choices=[2, 4])
    p.add_argument("--case", choices=list(CASES), action="append")
    args = p.parse_args()
    require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,31}", args.session), "session name")
    cases = cases_for(args)
    if args.action == "plan":
        for c in cases:
            for b, k in c.trials(args.profile):
                doc = documents(c, b, k, args.profile == "pilot")
                s = doc["sketch"]
                print(
                    c.name,
                    "B_MiB",
                    b,
                    "tiles",
                    k,
                    "input_B",
                    c.total,
                    "slice_B",
                    s["hyperparameters"]["slice_size_bytes"],
                    "channels",
                    s["solver"]["channel_candidates"],
                )
        return
    site.controller()
    folder = BASE / "runs" / args.session
    with (BASE / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "status":
            print(read(folder / "config.json")["profile"])
            for c in cases:
                root = folder / "cases" / c.name
                print(
                    c.name,
                    len(list(root.glob("b*-k*/pair.json"))),
                    "selected" if (root / "selected/selection.json").exists() else "-",
                    "timed" if (root / "result.json").exists() else "-",
                    "heat" if (folder / "events" / c.name / "audit.json").exists() else "-",
                )
            return
        site.check_files()
        if args.action == "export":
            require(not args.nodes and not args.case, "export requires all 24")
            freeze(folder, args.profile)
            export(folder, args.profile)
            return
        phases = PHASES if args.action == "all" else (args.action,)
        inventories = {}
        for n in sorted({c.nodes for c in cases}):
            info = site.ready(n, full=True)
            site.mpi_test(n, info)
            print(n, "nodes, manifest, topology and idle gates passed", flush=True)
            inventories[n] = info
        if args.action == "preflight":
            return
        freeze(folder, args.profile)
        for n, info in inventories.items():
            bind(folder / f"site-{n}.json", info)
        active = BASE / "in-progress.json"
        require(
            not active.exists(), "inspect previous job and its cleanup evidence first: " + str(active)
        )
        for phase in phases:
            for c in cases:
                if phase == "heat" and c.mib != 64:
                    continue
                print(phase, c.name, flush=True)
                write(active, dict(session=args.session, phase=phase, case=c.name))
                getattr(Task(folder, c, args.profile, inventories[c.nodes]), phase)()
                active.unlink()
        if args.action == "all" and len(cases) == 24 and args.profile != "pilot":
            export(folder, args.profile)


if __name__ == "__main__":
    main()

"""Controller. All on-site work stays under /root/repair-a100."""

import argparse
import csv
import fcntl
import re
import shutil
from statistics import mean, median, pstdev

from . import bench, selection, site, targets
from .binding import bind, check_heat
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
from .selection import RACE_ROUNDS, SIDES, group_cases, medians

PHASES = ("solve", "select", "bench", "heat")


def cases_for(args):
    subset = [c for c in CASES.values() if not args.nodes or args.nodes == c.nodes]
    if args.case:
        subset = [c for c in subset if c.name in args.case]
        require(len(subset) == len(set(args.case)), "case and nodes conflict")
    if args.profile != "pilot" and args.action in ("select", "all"):
        for g in {c.group for c in subset}:
            require(
                set(group_cases(g)).issubset(subset), f"{g}: joint selection requires all six sizes"
            )
    if args.action == "heat":
        require(not args.case or all(c.mib == 64 for c in subset), "heat requires 64 MiB")
        subset = [c for c in subset if c.mib == 64]
    return subset


def freeze(folder, profile):
    if profile != "pilot":
        bind(folder / "reference.json", targets.load())
    bind(
        folder / "config.json",
        dict(
            profile=profile,
            revision=PIN,
            hosts=addresses(),
            manifest=sha(BASE / "manifest.json"),
            reference=None if profile == "pilot" else targets.DIGEST,
            protocol="paired-curves-v1",
            tolerance_pct=targets.LIMIT_PCT,
            race_rounds=RACE_ROUNDS,
        ),
    )


def reference(folder):
    data = read(folder / "reference.json")
    targets.verified(data)
    return data


def summary(data):
    return {
        s: dict(median=median(v), low=min(v), high=max(v), cv=pstdev(v) / mean(v))
        for s, v in data.items()
    }


class Task:
    def __init__(self, session, case, profile, inventory):
        self.session, self.c, self.profile, self.inventory = session, case, profile, inventory
        self.dir = session / "cases" / case.name
        self.trials = {t.name: t for t in case.trials(profile)}
        self.select_path = self.dir / "selected" / "selection.json"
        self.race_path = self.dir / f"race-{profile}.json"
        group = case.name if profile == "pilot" else case.group
        self.decision_path = session / "groups" / f"{group}-{profile}.json"

    def check(self):
        snapshot = site.ready(self.c.nodes)
        require(all(snapshot[h]["ids"] == v["ids"] for h, v in self.inventory.items()), "changed GPUs")

    def pair(self, name):
        from .solve import pair

        return pair(self.dir / name, self.c, *self.trials[name].args(self.profile))

    def solve(self, *, reuse=True):
        from .solve import solve

        for name, trial in self.trials.items():
            if not (self.dir / name / "pair.json").exists():
                self.check()
            solve(self.dir / name, self.c, *trial.args(self.profile), reuse=reuse)

    def time(self, base, name, side, mode):
        return bench.launch(
            self.dir / base / name / side,
            self.c,
            self.dir / name,
            side,
            self.trials[name].buf,
            mode,
            self.inventory,
            self.check,
        )

    def race(self):
        order = list(self.trials)
        scores = {name: [] for name in order}
        controls = {name: [] for name in order}
        for name in order:
            self.pair(name)
            for side in SIDES:
                self.time("qualify", name, side, "check")
        for i in range(RACE_ROUNDS):
            for name in order if i % 2 == 0 else order[::-1]:
                for side in SIDES if i % 2 == 0 else SIDES[::-1]:
                    score = self.time(f"race-{i}", name, side, "race")
                    (controls if side == "initial" else scores)[name].append(score)
        bind(
            self.race_path, dict(order=order, scores=scores, controls=controls, pair_sha=self.hashes())
        )

    def hashes(self):
        return {n: sha(self.dir / n / "pair.json") for n in self.trials}

    def screen(self, used=None):
        info = read(self.race_path)
        require(
            info["order"] == list(self.trials) and info["pair_sha"] == self.hashes(),
            "selection input changed",
        )
        if used is not None:
            for name in self.trials:
                pair = self.pair(name)
                for side, field in (("initial", "controls"), ("final", "scores")):

                    def observe(base, mode, name=name, side=side, pair=pair):
                        return bench.evidence(
                            self.dir / base / name / side,
                            self.c,
                            side,
                            pair["buf"],
                            mode,
                            pair["sides"][side]["xml"],
                            used,
                        )

                    observe("qualify", "check")
                    values = [observe(f"race-{i}", "race") for i in range(RACE_ROUNDS)]
                    require(values == info[field][name], "selection timing mismatch")
        return medians(info)

    def selection_record(self, decision):
        winner = decision["winners"][self.c.name]
        choice = self.pair(winner)
        race = read(self.race_path)
        points = medians(race)
        fastest_initial = max(points, key=lambda n: points[n][0])
        return dict(
            **race,
            winner=winner,
            profile=self.profile,
            decision_sha=sha(self.decision_path),
            fastest_initial=fastest_initial,
            fastest_final=max(points, key=lambda n: points[n][1]),
            below_best_initial=points[winner][1] < points[fastest_initial][0],
            medians={n: v[1] for n, v in points.items()},
            buffer_bytes=choice["buf"] * M,
            changed=choice["changed"],
            sides=choice["sides"],
        )

    def select(self, decision):
        record = self.selection_record(decision)
        name = record["winner"]
        self.select_path.parent.mkdir(exist_ok=True, parents=True)
        for side in SIDES:
            for ext in (".xml", ".sidecar.json"):
                target = self.select_path.parent / (side + ext)
                source = self.dir / name / target.name
                if not target.exists():
                    shutil.copyfile(source, target)
                require(sha(target) == sha(source), "selection files changed")
        bind(self.select_path, record)
        print(self.c.name, name, record["medians"], "changed", record["changed"], flush=True)
        if record["below_best_initial"]:
            print(
                "WARNING: strongest initial control was faster. Inspect", self.select_path, flush=True
            )

    def selected(self, decision=None):
        if decision is None:
            decision = verified_decision(self)
        info = read(self.select_path)
        require(info == self.selection_record(decision), "incorrect winner or changed selection")
        name = info["winner"]
        for side in SIDES:
            for ext in (".xml", ".sidecar.json"):
                target = self.select_path.parent / (side + ext)
                require(
                    sha(target) == sha(self.dir / name / target.name), "selected XML/sidecar changed"
                )
        return name, self.pair(name)

    def bench(self):
        name, pair = self.selected()
        data = {side: [] for side in SIDES}
        for side in SIDES:
            self.time("formal/check", name, side, "check")
        for i in range(3):
            for side in SIDES if i % 2 == 0 else SIDES[::-1]:
                data[side].append(self.time(f"formal/{i}", name, side, "report"))
        stats = summary(data)
        bind(self.dir / "result.json", dict(selected=sha(self.select_path), values=data, stats=stats))
        print(self.c.name, stats, flush=True)

    def checked_benchmark(self, decision=None, used=None):
        if used is None:
            used = set()
        if decision is None:
            decision = verified_decision(self, used)
        name, pair = self.selected(decision)
        values = {s: [] for s in SIDES}
        receipts = {}
        for side in SIDES:
            for ix in ("check", "0", "1", "2"):
                root = self.dir / "formal" / ix / name / side
                mode = "check" if ix == "check" else "report"
                v = bench.evidence(
                    root, self.c, side, pair["buf"], mode, pair["sides"][side]["xml"], used
                )
                receipts[f"{side}-{ix}"] = sha(root / "result.json")
                if ix != "check":
                    values[side].append(v)
        result = read(self.dir / "result.json")
        require(
            result == dict(selected=sha(self.select_path), values=values, stats=summary(values)),
            "report/selection mismatch",
        )
        binding = dict(
            case=self.c.name,
            size_bytes=self.c.mib * M,
            trial=name,
            buffer_bytes=pair["buf"] * M,
            pair_sha=sha(self.dir / name / "pair.json"),
            selection_sha=sha(self.select_path),
            result_sha=sha(self.dir / "result.json"),
            receipts=receipts,
            model=pair["model"],
            model_sha=pair["model_sha"],
            xml={s: pair["sides"][s]["xml"] for s in SIDES},
            sidecar={s: pair["sides"][s]["sidecar"] for s in SIDES},
        )
        return name, pair, result, binding

    def heat(self):
        require(self.c.mib == 64, "wrong heatmap size")
        name, pair, _, identity = self.checked_benchmark()
        from .heat import generate

        generate(self.session, self.c, self.dir / name, pair["buf"], self.check, identity)


def group_tasks(task, profile=None):
    cases = [task.c] if task.profile == "pilot" else group_cases(task.c.group)
    return [Task(task.session, c, profile or task.profile, task.inventory) for c in cases]


def decision_for(tasks, used=None):
    first = tasks[0]
    points = {t.c.name: t.screen(used) for t in tasks}
    if first.profile == "pilot":
        choice = dict(winners={first.c.name: next(iter(first.trials))}, diagnostics={})
    else:
        choice = selection.optimize(first.c.group, points, reference(first.session))
    return dict(**choice, profile=first.profile, race_sha={t.c.name: sha(t.race_path) for t in tasks})


def verified_decision(task, used=None):
    decision = decision_for(group_tasks(task), used)
    require(read(task.decision_path) == decision, "group selection differs from the independent races")
    return decision


def active_task(folder, c, profile, inventory):
    task = Task(folder, c, profile, inventory)
    if profile == "wide" and not verified_decision(task)["winners"]:
        task = Task(folder, c, "extended", inventory)
    return task


def choose(tasks):
    path = tasks[0].decision_path
    decision = decision_for(tasks, set())
    bind(path, decision)
    if not decision["winners"]:
        print("NO FEASIBLE CURVE", path, flush=True)
        for case, d in decision["diagnostics"].items():
            print(
                case,
                "reference",
                d["target"],
                "best",
                d["best_final"],
                "reachable",
                d["reachable"],
                flush=True,
            )
        return False
    for task in tasks:
        task.select(decision)
    return True


def run_selection(tasks, execute):
    """A wide search expands only a group without any feasible six-size path."""
    groups = {}
    for t in tasks:
        groups.setdefault(t.decision_path, []).append(t)
    failed = []
    for group in groups.values():
        for t in group:
            execute(t, "race")
        if choose(group):
            continue
        first = group[0]
        if first.profile == "wide":
            extra = group_tasks(first, "extended")
            print("Extending search", first.c.group, flush=True)
            for phase in ("solve", "race"):
                for t in extra:
                    execute(t, phase)
            if choose(extra):
                continue
        failed.append(first.c.group)
    if failed:
        raise SystemExit(f"No admissible curve for {failed}. See groups/*.json. No relaxed selection.")


def export(folder, profile, *, include_heat=True):
    require(profile != "pilot", "pilot is for commissioning only")
    goal = reference(folder)
    rows, outputs, measured, used = [], {}, {}, set()
    for g in targets.GROUPS:
        first = active_task(folder, group_cases(g)[0], profile, {})
        decision = verified_decision(first, used)
        for task in group_tasks(first):
            c = task.c
            name, pair, result, identity = task.checked_benchmark(decision, used)
            for side in SIDES:
                item = pair["sides"][side]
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
                        result["stats"][side]["median"],
                        item["coverage"],
                        item["unmeasured_modes"],
                    ]
                )
            outputs[c.name] = result["values"]
            measured[c.name] = (name, pair, result["stats"], read(task.select_path))
            if include_heat and c.mib == 64:
                check_heat(folder, c, identity)
    report = folder / "修复" / "修复前后algbw.csv"
    bench.output_csv(report, outputs)
    with (folder / "selection.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "group size_bytes trial phase NCCL_BUFFSIZE channels chunks step_bytes passes xml_sha256 changed rounds model_us algbw_GBs coverage missing_modes".split()
        )
        w.writerows(rows)
    print(report, "24 rows", flush=True)
    return selection.report(folder, goal, measured)


def evaluate(folder, profile, include_heat):
    result = export(folder, profile, include_heat=include_heat)
    if not result["passed"]:
        print("Holdout did not meet the curve requirements. Raw results retained.", flush=True)
        raise SystemExit(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("plan", "preflight", "all", "status", "export", "assess", *PHASES)
    )
    p.add_argument("--session", default="main")
    p.add_argument("--profile", choices=PROFILES, default="wide")
    p.add_argument("--nodes", type=int, choices=[2, 4])
    p.add_argument("--case", choices=list(CASES), action="append")
    p.add_argument(
        "--fresh-calibration",
        action="store_true",
        help="disable reuse for new solves, including selection extensions",
    )
    args = p.parse_args()
    require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,31}", args.session), "session name")
    cases = cases_for(args)
    if args.action == "plan":
        for c in cases:
            for trial in c.trials(args.profile):
                doc = documents(c, *trial.args(args.profile))
                s = doc["sketch"]
                print(
                    c.name,
                    trial.name,
                    "B_MiB",
                    trial.buf,
                    "tiles",
                    trial.tiles,
                    "input_B",
                    c.total,
                    "slice_B",
                    s["hyperparameters"]["slice_size_bytes"],
                    "strategy",
                    trial.strategy,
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
        if args.action in ("export", "assess"):
            require(
                not args.nodes and not args.case and (folder / "config.json").is_file(),
                "export/assess requires an existing session with all 24",
            )
            freeze(folder, args.profile)
            evaluate(folder, args.profile, args.action == "export")
            return
        phases = PHASES if args.action == "all" else (args.action,)
        if args.action != "preflight" and args.profile != "pilot":
            targets.load()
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

        def execute(task, phase):
            print(phase, task.c.name, task.profile, flush=True)
            write(
                active, dict(session=args.session, phase=phase, case=task.c.name, profile=task.profile)
            )
            if phase == "solve":
                task.solve(reuse=not args.fresh_calibration)
            else:
                getattr(task, phase)()
            active.unlink()

        for phase in phases:
            if phase == "select":
                run_selection(
                    [Task(folder, c, args.profile, inventories[c.nodes]) for c in cases], execute
                )
                continue
            order = sorted(cases, key=lambda c: (c.op, c.mib, -c.nodes)) if phase == "solve" else cases
            for c in order:
                if phase == "heat" and c.mib != 64:
                    continue
                ctor = Task if phase == "solve" else active_task
                execute(ctor(folder, c, args.profile, inventories[c.nodes]), phase)
        if args.action == "all" and len(cases) == 24 and args.profile != "pilot":
            evaluate(folder, args.profile, True)


if __name__ == "__main__":
    main()

"""NICusage historical schedule pairing. No calibration, synthesis or repair."""

import argparse
import csv
import fcntl
import re
import shutil
from functools import partial
from pathlib import Path
from statistics import median

from . import bench, site, targets
from .binding import bind
from .nic_catalog import (
    PACK_SHA,
    READY_SHA,
    SOURCE,
    WEIGHTS,
    catalog,
    digest,
    names,
    prepared,
    xml,
)
from .nic_select import BOUNDS, in_band, matches, optimize
from .plan import BASE, CASES, PIN, M, addresses, require, sha, write
from .run import summary
from .selection import RACE_ROUNDS, SIDES, assess_point, group_cases

PROTOCOL = "NICusage-matched-v1"
FORMAL_ROUNDS = 3


def buffers(case, profile):
    return [case.cap] if profile == "cap" else [case.cap, case.cap // 2, case.cap // 4]


def lineup(case, profile):
    return [(b, n) for b in buffers(case, profile) for n in names(case.group)]


def screening(case, profile):
    jobs = lineup(case, profile)
    for b, name in jobs:
        yield b, name, "check", "check"
    for i in range(RACE_ROUNDS):
        for b, name in reversed(jobs) if i % 2 else jobs:
            yield b, name, "race", str(i)


def reporting():
    for side in SIDES:
        yield side, "check", "check"
    for i in range(FORMAL_ROUNDS):
        for side in reversed(SIDES) if i % 2 else SIDES:
            yield side, "report", str(i)


def describe(cases, profile):
    targets.load()
    print(len(prepared()), "activated XMLs verified against 72 originals")
    total = 0
    for case in cases:
        data = [xml(n, case, b)[1] for b, n in lineup(case, profile)]
        count = len(data) * (1 + RACE_ROUNDS)
        total += count
        print(
            case.name,
            "B_MiB",
            buffers(case, profile),
            "configurations",
            len(data),
            "step_bytes",
            min(v["step_bytes"] for v in data),
            max(v["step_bytes"] for v in data),
            "max_passes",
            max(v["passes"] for v in data),
            "screen_mpirun",
            count,
        )
    print(
        "screen_mpirun",
        total,
        "formal_mpirun_if_selected",
        len(cases) * len(list(reporting())),
        "captures_if_selected",
        10 * sum(c.mib == 64 for c in cases),
    )


class Experiment:
    def __init__(self, folder, profile, reference):
        self.folder = folder
        self.profile = profile
        self.reference = reference
        self.inventory = {}
        self.staged = set()
        self.raw = folder / "xml"

    def freeze(self, *, manifest=None):
        bind(
            self.folder / "config.json",
            dict(
                protocol=PROTOCOL,
                profile=self.profile,
                source=SOURCE,
                catalog=PACK_SHA,
                activated=READY_SHA,
                vericcl=PIN,
                weights=WEIGHTS,
                manifest=sha(manifest or BASE / "manifest.json"),
                addresses=addresses(),
                reference=self.reference,
                screen_rounds=RACE_ROUNDS,
                report_rounds=FORMAL_ROUNDS,
                tolerance_percent=targets.LIMIT_PCT,
                bounds_percent=BOUNDS,
            ),
        )

    def ready(self, c):
        if c.nodes not in self.inventory:
            info = site.ready(c.nodes, full=True)
            bind(self.folder / f"site-{c.nodes}.json", info)
            site.mpi_test(c.nodes, info)
            self.inventory[c.nodes] = info

    def check(self, c):
        now = site.ready(c.nodes)
        require(
            all(now[h]["ids"] == v["ids"] for h, v in self.inventory[c.nodes].items()),
            "GPU changed",
        )

    def perform(self, c, phase, callback):
        self.ready(c)
        active = BASE / "in-progress.json"
        require(not active.exists(), "inspect the previous job")
        write(
            active,
            dict(session=self.folder.name, case=c.name, phase=phase, profile=PROTOCOL),
        )
        callback()
        active.unlink()

    def run_one(self, out, c, folder, side, b, mode):
        return bench.launch(
            out,
            c,
            folder,
            side,
            b,
            mode,
            self.inventory[c.nodes],
            lambda: self.check(c),
            archive_logs=True,
            staged=self.staged,
        )

    def root(self, c):
        return self.folder / "cases" / c.name

    def smoke(self, c, n):
        b = c.cap
        raw, _ = xml(n, c, b)
        require(sha(self.raw / c.name / (n + ".xml")) == digest(raw), "pilot XML mismatch")
        for mode in ("check", "race"):
            path = self.folder / "pilot" / c.name / n / mode
            self.run_one(path, c, self.raw / c.name, n, b, mode)
            y = bench.evidence(path, c, n, b, mode, digest(raw))
        print("pilot only", c.name, n, "B_MiB", b, "in_place_GBs", y, flush=True)

    def screen(self, c):
        for b, n, mode, index in screening(c, self.profile):
            root = self.root(c) / "screen" / f"b{b}" / n / index
            require(
                sha(self.raw / c.name / (n + ".xml")) == digest(xml(n, c, b)[0]),
                "screen input changed",
            )
            self.run_one(root, c, self.raw / c.name, n, b, mode)
        medians = self.screened(c, set(), create=True)
        pilot = matches(c, medians, self.reference[c.name])
        bind(self.root(c) / "matches.json", pilot)
        print(
            c.name,
            "near finals",
            len(pilot["finals"]),
            "matches",
            pilot["eligible_pairs"],
            "nearest",
            pilot["nearest"],
            flush=True,
        )

    def screened(self, c, used, create=False):
        samples = {str(b): {n: [] for n in names(c.group)} for b in buffers(c, self.profile)}
        hashes = {}
        ids = {n: digest(xml(n, c, c.cap)[0]) for n in names(c.group)}
        for n, d in ids.items():
            require(sha(self.raw / c.name / (n + ".xml")) == d, "screen XML changed")
        for b, n, mode, index in screening(c, self.profile):
            k = f"b{b}/{n}/{index}"
            root = self.root(c) / "screen" / k
            v = bench.evidence(root, c, n, b, mode, ids[n], used)
            hashes[k] = sha(root / "result.json")
            if mode == "race":
                samples[str(b)][n].append(v)
        medians = {b: {n: median(seq) for n, seq in row.items()} for b, row in samples.items()}
        path = self.root(c) / "screen.json"
        require(create or path.is_file(), "run screen first")
        bind(path, dict(medians=medians, values=samples, receipts=hashes, xml=ids))
        return medians

    def select(self, group, used, create=False):
        cases = group_cases(group)
        points = {c.name: self.screened(c, used) for c in cases}
        record = optimize(group, points, self.reference)
        record["screen_sha"] = {c.name: sha(self.root(c) / "screen.json") for c in cases}
        path = self.folder / "groups" / (group + ".json")
        require(create or path.is_file(), "run select first")
        bind(path, record)
        if not record["selected"]:
            print(
                group,
                "NO MATCH",
                [(k, v["status"]) for k, v in record["report"].items()],
                flush=True,
            )
            return {}
        result = {}
        for c in cases:
            pair = record["selected"][c.name]
            target = self.root(c) / "selected"
            pair = dict(
                **pair,
                group_sha=sha(path),
                case=c.name,
                protocol=PROTOCOL,
                xml={},
                geometry={},
            )
            for side in SIDES:
                raw, geom = xml(pair[side], c, pair["buf"])
                dest = target / (side + ".xml")
                if create and not dest.exists():
                    target.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_suffix(".part")
                    shutil.copyfile(self.raw / c.name / (pair[side] + ".xml"), tmp)
                    tmp.replace(dest)
                require(sha(dest) == digest(raw), "timed XML differs from screen")
                pair["xml"][side] = digest(raw)
                pair["geometry"][side] = geom
            require(len(set(pair["xml"].values())) == 2, "identical XMLs")
            require(create or (target / "selection.json").is_file(), "uncommitted pair")
            bind(target / "selection.json", pair)
            result[c.name] = pair
            if create:
                print(
                    c.name,
                    pair["initial"],
                    pair["final"],
                    "B_MiB",
                    pair["buf"],
                    "screen_ratio",
                    round(pair["y"] / pair["x"], 4),
                    "similarity",
                    pair["score"],
                    flush=True,
                )
        return result

    def time(self, c, pair):
        root = self.root(c)
        for side, mode, index in reporting():
            require(
                sha(root / "selected" / (side + ".xml")) == pair["xml"][side],
                "holdout XML changed",
            )
            self.run_one(
                root / "formal" / side / index,
                c,
                root / "selected",
                side,
                pair["buf"],
                mode,
            )
        self.measured(c, pair, set(), create=True)

    def measured(self, c, pair, used, create=False):
        root = self.root(c)
        data = {s: [] for s in SIDES}
        receipts = {}
        for side, mode, index in reporting():
            dest = root / "formal" / side / index
            y = bench.evidence(dest, c, side, pair["buf"], mode, pair["xml"][side], used)
            receipts[side + "/" + index] = sha(dest / "result.json")
            if mode == "report":
                data[side].append(y)
        result = root / "result.json"
        require(create or result.exists(), "missing formal measurements")
        sel = sha(root / "selected/selection.json")
        bind(
            result,
            dict(receipts=receipts, values=data, stats=summary(data), selection_sha=sel),
        )
        identity = dict(
            case=c.name,
            protocol=PROTOCOL,
            size_bytes=c.mib * M,
            buffer_bytes=pair["buf"] * M,
            selection_sha=sel,
            result_sha=sha(result),
            xml=pair["xml"],
        )
        return data, identity

    def heat(self, c, pair, identity, verify=False):
        from . import nic_heat

        if verify:
            nic_heat.verify(self.folder, c, identity)
        else:
            nic_heat.generate(
                self.folder,
                c,
                self.root(c) / "selected",
                pair,
                identity,
                lambda: self.check(c),
            )

    def assess(self, groups, include_heat):
        used = set()
        data = {}
        rows = []
        failures = []
        for g in groups:
            prev = None
            chosen = self.select(g, used)
            if not chosen:
                failures.append(g + ":no_matching_curve")
                continue
            for c in group_cases(g):
                pair = chosen[c.name]
                values, identity = self.measured(c, pair, used)
                data[c.name] = values
                if include_heat and c.mib == 64:
                    self.heat(c, pair, identity, verify=True)
                goal = self.reference[c.name]
                stats = summary(values)
                x, y = (stats[s]["median"] for s in SIDES)
                prev, status, steps, issues = assess_point(x, y, goal, prev)
                if not in_band(c.op, x, y):
                    issues.append("ratio")
                failures.extend(c.name + ":" + s for s in issues)
                rows.append(
                    dict(
                        case=c.name,
                        initial=pair["initial"],
                        final=pair["final"],
                        buf_MiB=pair["buf"],
                        initial_GBs=x,
                        final_GBs=y,
                        ratio=y / x,
                        target_GBs=goal,
                        relative_error_pct=100 * (y / float(goal) - 1),
                        initial_step=steps[0],
                        final_step=steps[1],
                        band=status,
                        screen_initial=pair["x"],
                        screen_final=pair["y"],
                        initial_cv=stats["initial"]["cv"],
                        final_cv=stats["final"]["cv"],
                        cv_gt_5pct=any(stats[s]["cv"] > 0.05 for s in SIDES),
                        **{s + "_" + k: v for s in SIDES for k, v in pair["geometry"][s].items()},
                        **pair["similarity"],
                        issues="|".join(issues) or "ok",
                        initial_sha=pair["xml"]["initial"],
                        final_sha=pair["xml"]["final"],
                    )
                )
        out = self.folder / "NIC配对"
        if len(groups) == 1:
            out = out / groups[0]
        out.mkdir(exist_ok=True, parents=True)
        if rows:
            with (out / "配对明细.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        if set(data) == set(CASES):
            bench.output_csv(out / "配对algbw.csv", data)
        write(
            out / ("export.json" if include_heat else "assessment.json"),
            dict(
                protocol=PROTOCOL,
                groups=list(groups),
                measured_cases=len(data),
                passed=not failures,
                failures=failures,
                heat_verified=include_heat and len(data) == 6 * len(groups),
                unstable=[r["case"] for r in rows if r["cv_gt_5pct"]],
            ),
        )
        print(out, "measured", len(data), "failures", failures)
        return not failures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=(
            "plan",
            "prepare",
            "smoke",
            "screen",
            "select",
            "bench",
            "heat",
            "plot",
            "assess",
            "export",
            "all",
        ),
    )
    p.add_argument("--session", default="pair01")
    p.add_argument("--buffers", choices=("full", "cap"), default="full")
    p.add_argument("--number", type=int, help="XML number for smoke only")
    p.add_argument("--fonts", type=Path, help="Times New Roman directory for plot")
    p.add_argument(
        "--compat17", action="store_true", help="write a 17-column copy with empty model columns"
    )
    p.add_argument("--previous-manifest", type=Path, help="plot a completed a77c7b1 session only")
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--group", choices=targets.GROUPS)
    scope.add_argument("--case", choices=CASES)
    a = p.parse_args()
    require(
        a.action == "plot" or (not a.previous_manifest and not a.fonts and not a.compat17),
        "--previous-manifest, --compat17 and --fonts are only valid for plot",
    )
    require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,27}", a.session), "invalid session")
    require(
        not a.case or a.action in ("plan", "screen", "smoke"),
        "select, bench and heat need a whole group",
    )
    groups = [a.group] if a.group else [CASES[a.case].group] if a.case else targets.GROUPS
    cases = [CASES[a.case]] if a.case else [c for g in groups for c in group_cases(g)]
    if a.action == "smoke":
        require(a.case and a.number, "smoke requires --case and --number")
        pilot = f"vericcl-{cases[0].group}-{a.number}"
        require(pilot in names(cases[0].group), "unknown XML")
    else:
        require(a.number is None, "--number is a pilot option")
    if a.action == "plan":
        describe(cases, a.buffers)
        return
    site.controller()
    with (BASE / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(
            not (BASE / "in-progress.json").exists(),
            "check the interrupted job and cleanup evidence first",
        )
        site.check_files()
        exp = Experiment(BASE / "runs" / ("nic-" + a.session), a.buffers, targets.load())
        if a.action not in ("prepare", "smoke", "screen", "all"):
            require((exp.folder / "config.json").is_file(), "start with prepare or screen")
        catalog()
        if a.action == "plot":
            from .nic_plot import draw_groups, old_manifest

            archived = a.previous_manifest is not None
            exp.freeze(manifest=old_manifest(a.previous_manifest) if archived else None)
            draw_groups(exp, groups, archived=archived, fonts=a.fonts, compat17=a.compat17)
            return
        exp.freeze()
        if a.action in ("prepare", "smoke", "screen", "all"):
            print(len(prepared(exp.raw)), "verified XMLs", exp.raw, flush=True)
            if a.action == "prepare":
                return
        if a.action == "smoke":
            exp.perform(cases[0], "smoke", partial(exp.smoke, cases[0], pilot))
            return
        if a.action in ("assess", "export"):
            if not exp.assess(groups, a.action == "export"):
                raise SystemExit(2)
            return
        used = set()
        failed = []
        for g in groups:
            if a.action in ("screen", "all"):
                for c in cases:
                    if c.group == g:
                        exp.perform(c, "screen", partial(exp.screen, c))
                if a.action == "screen":
                    continue
            pairs = exp.select(g, used, create=a.action in ("select", "all"))
            if not pairs:
                failed.append(g)
                continue
            if a.action in ("bench", "all"):
                for c in group_cases(g):
                    exp.perform(c, "bench", partial(exp.time, c, pairs[c.name]))
            if a.action in ("heat", "all"):
                c = CASES[g + "-64"]
                _, identity = exp.measured(c, pairs[c.name], used)
                exp.perform(c, "heat", partial(exp.heat, c, pairs[c.name], identity))
        if a.action == "all" and not exp.assess(groups, True):
            raise SystemExit(2)
        if failed:
            print("No matching six-size curve:", failed)
            raise SystemExit(2)


if __name__ == "__main__":
    main()

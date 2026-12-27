"""Screen genuine VeriCCL repairs exhaustively or stop at the first eligible six-size curve."""

import argparse
import csv
import fcntl
import re
import shutil
from functools import partial
from pathlib import Path
from statistics import median

from . import bench, nic_first, site, targets
from .binding import bind
from .nic_catalog import (
    INDEX_SHA,
    PACK_SHA,
    RAIL_SHA,
    RAIL_INDEX,
    RAIL_SOURCE,
    WEIGHTS,
    catalog,
    digest,
    names,
    prepared,
    xml,
)
from .nic_select import BOUNDS, in_band, matches, measured_pairs, optimize
from .plan import BASE, CASES, PIN, M, addresses, require, sha, write
from .run import summary
from .selection import RACE_ROUNDS, SIDES, assess_point, group_cases

PROTOCOL = "VeriCCL-size-pairs-v3"
FORMAL_ROUNDS = 3


def buffers(case, profile):
    require(profile in ("cap", "4", "16"), "unknown fixed buffer")
    return [case.cap if profile == "cap" else int(profile)]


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


def describe(cases, profile, first=False):
    targets.load()
    print(len(prepared()), "unique XMLs", len(catalog()["pairs"]), "directed repairs")
    label = "screen_mpirun_max" if first else "screen_mpirun"
    if first:
        print(
            "first feasible curve; screen_mpirun_min_if_matched", len(cases) * 2 * (1 + RACE_ROUNDS)
        )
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
            label,
            count,
        )
    print(
        label,
        total,
        "formal_mpirun_if_selected",
        len(cases) * len(list(reporting())),
        "captures_if_selected",
        10 * sum(c.mib == 64 for c in cases),
    )


class Experiment:
    def __init__(self, folder, profile, reference, policy="fastest"):
        require(policy in ("fastest", "strict", "first"), "unknown policy")
        self.folder = folder
        self.policy = policy
        self.results = folder / policy
        self.profile = profile
        self.reference = reference
        self.inventory = {}
        self.staged = set()
        self.raw = folder / "xml"

    def freeze(self):
        bind(
            self.folder / "config.json",
            dict(
                protocol=PROTOCOL,
                profile=self.profile,
                catalog=PACK_SHA,
                rail_catalog=RAIL_SHA,
                rail_ledger=RAIL_INDEX,
                rail_vericcl=RAIL_SOURCE,
                ledger=INDEX_SHA,
                vericcl=PIN,
                weights=WEIGHTS,
                manifest=sha(BASE / "manifest.json"),
                addresses=addresses(),
                reference=self.reference,
                screen_rounds=RACE_ROUNDS,
                report_rounds=FORMAL_ROUNDS,
                tolerance_percent=targets.LIMIT_PCT,
                bounds_percent=BOUNDS,
                **({"early_stop": "first-prefer-ratio-v2"} if self.policy == "first" else {}),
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
            dict(session=self.folder.name, case=c.name, phase=phase, profile=getattr(self, "protocol", PROTOCOL)),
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

    def point(self, c):
        return self.results / "cases" / c.name

    def smoke(self, c, n):
        b = buffers(c, self.profile)[0]
        raw, _ = xml(n, c, b)
        require(sha(self.raw / c.group / (n + ".xml")) == digest(raw), "pilot XML mismatch")
        for mode in ("check", "race"):
            path = self.folder / "pilot" / c.name / n / mode
            self.run_one(path, c, self.raw / c.group, n, b, mode)
            y = bench.evidence(path, c, n, b, mode, digest(raw))
        print("pilot only", c.name, n, "B_MiB", b, "in_place_GBs", y, flush=True)

    def screen(self, c):
        if self.policy == "first":
            return self.first_screens([c], set(), create=True)
        for b, n, mode, index in screening(c, self.profile):
            root = self.root(c) / "screen" / f"b{b}" / n / index
            require(
                sha(self.raw / c.group / (n + ".xml")) == digest(xml(n, c, b)[0]),
                "screen input changed",
            )
            self.run_one(root, c, self.raw / c.group, n, b, mode)
        medians = self.screened(c, set(), create=True)
        self.screen_report(c, medians, self.root(c))

    def screen_report(self, c, medians, folder, *, require_ratio=True):
        partial_screen = self.policy == "first"
        pilot = matches(
            c, medians, self.reference[c.name], partial=partial_screen, require_ratio=require_ratio
        )
        if partial_screen:
            pilot["ratio_required"] = require_ratio
        bind(folder / "matches.json", pilot)
        ranked = sorted(
            measured_pairs(c, medians, self.reference[c.name], partial=partial_screen),
            key=lambda r: (-r["y"], r["pair_id"], -r["buf"]),
        )
        path = folder / "ranking.csv"
        with path.with_suffix(".part").open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(
                [
                    "pair_id",
                    "initial",
                    "final",
                    "source_MiB",
                    "buffer_MiB",
                    "initial_GBs",
                    "final_GBs",
                    "ratio",
                    "near_target",
                    "ratio_ok",
                    "similarity",
                ]
            )
            for r in ranked:
                out.writerow(
                    [
                        r["pair_id"],
                        r["initial"],
                        r["final"],
                        "|".join(map(str, r["source_mib"])),
                        r["buf"],
                        r["x"],
                        r["y"],
                        r["y"] / r["x"],
                        r["near_target"],
                        r["ratio_ok"],
                        r["score"],
                    ]
                )
        path.with_suffix(".part").replace(path)
        if partial_screen:
            print(
                c.name,
                "measured XML/buffer configurations",
                sum(map(len, medians.values())),
                "of",
                len(lineup(c, self.profile)),
                "eligible pairs",
                pilot["eligible_pairs"],
                "nearest measured Final",
                pilot["nearest"],
                flush=True,
            )
            return
        winner = pilot["fastest"]
        print(
            c.name,
            "fastest final",
            winner["final"],
            winner["y"],
            "GB/s",
            winner["buf"],
            "MiB buffer",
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
        ids = {n: digest(xml(n, c, buffers(c, self.profile)[0])[0]) for n in names(c.group)}
        for n, d in ids.items():
            require(sha(self.raw / c.group / (n + ".xml")) == d, "screen XML changed")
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

    def first_endpoint(self, c, b, name, used, allow_launch):
        """A configuration is complete only after one check and five distinct timings."""
        folder = self.raw / c.group
        expected = catalog()["items"][name]["sha256"]
        require(sha(folder / (name + ".xml")) == expected, "screen XML changed")
        jobs = [("check", "check")] + [("race", str(i)) for i in range(RACE_ROUNDS)]
        endpoint = self.root(c) / "screen" / f"b{b}" / name
        marker = endpoint / "complete.json"
        launch = allow_launch and not marker.exists()
        samples, hashes = [], {}

        def collect():
            for mode, index in jobs:
                root = endpoint / index
                receipt = root / "result.json"
                if launch and not receipt.is_file():
                    self.run_one(root, c, folder, name, b, mode)
                require(receipt.is_file(), f"missing {mode} receipt at {root}")
                value = bench.evidence(root, c, name, b, mode, expected, used)
                hashes[index] = sha(receipt)
                if mode == "race":
                    samples.append(value)

        if launch:
            self.perform(c, "screen", collect)
        else:
            require(marker.is_file(), f"missing completed screen at {endpoint}")
            collect()
        bind(marker, hashes)
        return expected, hashes, samples

    def first_screens(self, cases, used, create=False):
        """Launch only the next required XML, or replay exactly that sequence from receipts."""
        preview = len(cases) == 1
        if preview and (self.root(cases[0]) / "screen.json").is_file():
            # A group may have dropped the ratio before this size. Never extend a sealed screen.
            print("Verifying sealed group. Read the case report in", self.root(cases[0]))
            return self.first_screens(group_cases(cases[0].group), used)
        folders = {c.name: self.root(c) / "preview" if preview else self.root(c) for c in cases}
        evidence = {
            c.name: dict(
                values={}, receipts={}, xml={}, order=[], limit=len(lineup(c, self.profile))
            )
            for c in cases
        }

        def measure(c, b, name):
            data = evidence[c.name]
            sealed = (self.root(c) / "screen.json").exists() or (
                folders[c.name] / "screen.json"
            ).exists()
            expected, hashes, samples = self.first_endpoint(c, b, name, used, create and not sealed)
            data["xml"][name] = expected
            data["order"].append([b, name])
            data["receipts"][f"b{b}/{name}"] = hashes
            data["values"].setdefault(str(b), {})[name] = samples
            return median(samples)

        if not create:
            require(
                all((d / "screen.json").is_file() for d in folders.values()),
                "run screen --group first (a one-size preview alone cannot lock a curve)",
            )
        points = nic_first.search(cases, buffers(cases[0], self.profile), self.reference, measure)
        if preview:
            case = cases[0]
            pilot = matches(case, points[case.name], self.reference[case.name], partial=True)
            require_ratio = bool(pilot["eligible_pairs"])
            record = None
        else:
            record = optimize(cases[0].group, points, self.reference, self.policy)
            require_ratio = not record["ratio_fallback"]
        if create and not require_ratio:
            print("No feasible selection with the preferred ratios. Dropped only the ratio band.")
        for c in cases:
            data = evidence[c.name]
            data.update(
                medians=points[c.name],
                preview=preview,
                configurations=len(data["order"]),
                ratio_required=require_ratio,
            )
            bind(folders[c.name] / "screen.json", data)
            if create:
                self.screen_report(c, points[c.name], folders[c.name], require_ratio=require_ratio)
        return points, record

    def select(self, group, used, create=False):
        cases = group_cases(group)
        if self.policy == "first":
            points, record = self.first_screens(cases, used)
            total = sum(len(lineup(c, self.profile)) for c in cases)
            tested = sum(len(table) for case in points.values() for table in case.values())
            stop = "first_without_ratio" if record["ratio_fallback"] else "first_feasible"
            record["screening"] = dict(
                stop=stop if record["selected"] else "no_feasible_curve",
                configurations=tested,
                limit=total,
                screen_mpirun=tested * (1 + RACE_ROUNDS),
                saved_mpirun=(total - tested) * (1 + RACE_ROUNDS),
            )
            if create:
                print(group, record["screening"], flush=True)
        else:
            points = {c.name: self.screened(c, used) for c in cases}
            record = optimize(group, points, self.reference, self.policy)
        record["screen_sha"] = {c.name: sha(self.root(c) / "screen.json") for c in cases}
        path = self.results / "groups" / (group + ".json")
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
            if self.policy == "first":
                pair = dict(**pair, ratio_fallback=record["ratio_fallback"])
            target = self.point(c) / "selected"
            pair = dict(
                **pair,
                group_sha=sha(path),
                policy=self.policy,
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
                    shutil.copyfile(self.raw / c.group / (pair[side] + ".xml"), tmp)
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
                    pair["pair_id"],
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
        root = self.point(c)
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
        root = self.point(c)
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
            nic_heat.verify(self.results, c, identity)
        else:
            nic_heat.generate(
                self.results,
                c,
                self.point(c) / "selected",
                pair,
                identity,
                lambda: self.check(c),
            )

    def assess(self, groups, include_heat):
        used = set()
        data = {}
        rows = []
        failures = []
        fallback_groups = []
        ratio_outside = []
        for g in groups:
            prev = None
            chosen = self.select(g, used)
            if not chosen:
                failures.append(g + ":no_matching_curve")
                continue
            if self.policy == "first" and chosen[group_cases(g)[0].name]["ratio_fallback"]:
                fallback_groups.append(g)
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
                ratio_ok = in_band(c.op, x, y)
                if not ratio_ok:
                    if self.policy == "first":
                        ratio_outside.append(c.name)
                    else:
                        issues.append("ratio")
                failures.extend(c.name + ":" + s for s in issues)
                rows.append(
                    dict(
                        case=c.name,
                        policy=self.policy,
                        pair_id=pair["pair_id"],
                        source_MiB="|".join(map(str, pair["source_mib"])),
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
                if self.policy == "first":
                    rows[-1].update(
                        ratio_fallback=pair["ratio_fallback"],
                        screen_ratio_ok=pair["ratio_ok"],
                        ratio_ok=ratio_ok,
                    )
        out = self.results / "修复"
        if len(groups) == 1:
            out = out / groups[0]
        out.mkdir(exist_ok=True, parents=True)
        if rows:
            with (out / "配对明细.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        if set(data) == set(CASES):
            bench.output_csv(out / "修复前后algbw.csv", data)
        write(
            out / ("export.json" if include_heat else "assessment.json"),
            dict(
                protocol=PROTOCOL,
                policy=self.policy,
                groups=list(groups),
                complete=len(data) == 6 * len(groups),
                measured_cases=len(data),
                passed=not failures,
                failures=failures,
                heat_verified=include_heat and len(data) == 6 * len(groups),
                unstable=[r["case"] for r in rows if r["cv_gt_5pct"]],
                **(
                    dict(ratio_fallback_groups=fallback_groups, ratio_outside=ratio_outside)
                    if self.policy == "first"
                    else {}
                ),
            ),
        )
        if self.policy == "first":
            print("ratio_fallback_groups", fallback_groups, "formal ratio_outside", ratio_outside)
        print(out, "measured", len(data), "failures", failures)
        return len(data) == 6 * len(groups) if self.policy == "fastest" else not failures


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
    p.add_argument("--session", default="size01")
    p.add_argument("--buffers", choices=("cap", "4", "16"), default="cap")
    p.add_argument("--policy", choices=("fastest", "strict", "first"), default="fastest")
    p.add_argument(
        "--early-stop",
        action="store_true",
        help="select --policy first: prefer the ratio bands, drop them only if no six-size curve fits",
    )
    p.add_argument("--number", type=int, help="XML number for smoke only")
    p.add_argument("--fonts", type=Path, help="Times New Roman directory for plot")
    p.add_argument(
        "--compat17", action="store_true", help="write a 17-column copy with empty model columns"
    )
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--group", choices=targets.GROUPS)
    scope.add_argument("--case", choices=CASES)
    a = p.parse_args()
    if a.early_stop:
        a.policy = "first"
    if a.policy == "first":
        print(
            "policy=first: prefer the ratio bands, then relax only those if needed; results in first/"
        )
    require(
        a.action == "plot" or (not a.fonts and not a.compat17),
        "--compat17 and --fonts are only valid for plot",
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
        describe(cases, a.buffers, first=a.policy == "first")
        return
    site.controller()
    with (BASE / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(
            not (BASE / "in-progress.json").exists(),
            "check the interrupted job and cleanup evidence first",
        )
        site.check_files()
        exp = Experiment(BASE / "runs" / ("nic-" + a.session), a.buffers, targets.load(), a.policy)
        if a.action not in ("prepare", "smoke", "screen", "all"):
            require((exp.folder / "config.json").is_file(), "start with prepare or screen")
        catalog()
        exp.freeze()
        if a.action == "plot":
            from .nic_plot import draw_groups

            draw_groups(exp, groups, fonts=a.fonts, compat17=a.compat17)
            return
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
                subset = [c for c in cases if c.group == g]
                if exp.policy == "first":
                    exp.first_screens(subset, set(), create=True)
                else:
                    for c in subset:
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

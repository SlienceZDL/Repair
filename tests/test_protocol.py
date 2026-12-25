"""No network, no GPU, no benchmark data. Fixtures use simple arithmetic."""

import csv
import hashlib
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from repair import bench, binding, grid, plain, plot, rank, run, site, targets
from repair.plan import CASES, NETWORK, SIZES, M, documents, read, sha, topology, write
from repair.run import Task, export


class Site(unittest.TestCase):
    def test_linkage(self):
        expected = (
            f"libnccl.so.2 => {site.LIB}/libnccl.so.2\nlibmpi.so.40 => {site.MPI}/lib/libmpi.so.40"
        )
        site.verify_linkage("fixture", expected)
        for bad in (
            expected.replace(str(site.MPI), "/usr"),
            expected.replace(str(site.LIB), "/lib"),
            expected + "\nlibcuda.so => not found",
            expected + "\nlibcudart.so.13",
        ):
            with self.assertRaises(ValueError):
                site.verify_linkage("fixture", bad)

    @patch.object(site, "command", return_value='[{"addr_info":[{"local":"192.0.2.1"}]}]')
    def test_gid(self, command):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key, value in {
                "speed": "200000",
                "mtu": "1500",
                "bonding/mode": "802.3ad 4",
                "state": "4: ACTIVE",
                "link_layer": "Ethernet",
                "gids/3": "::ffff:c000:201",
                "gid_attrs/ndevs/3": "bond1",
                "gid_attrs/types/3": "RoCE v2",
            }.items():
                file = root / key
                file.parent.mkdir(exist_ok=True, parents=True)
                file.write_text(value + "\n")
            site.verify_bond(1, root, root)
            self.assertEqual(command.call_args.args[0][-1], "bond1")
            for value in ("::ffff:c000:202", "::0"):
                (root / "gids/3").write_text(value)
                with self.assertRaises(ValueError):
                    site.verify_bond(1, root, root)


class Matrix(unittest.TestCase):
    @patch.dict(os.environ, {"REPAIR_ON_SITE": "0"})
    def test_matrix(self):
        self.assertEqual(len(CASES), 24)
        self.assertEqual(sum(len(c.trials("wide")) for c in CASES.values()), 260)
        self.assertEqual(sum(len(c.trials("extended")) for c in CASES.values()), 564)
        self.assertEqual(CASES["ag-4x8-4"].tile_counts, (1,))
        self.assertEqual(CASES["ag-2x8-4"].tile_counts, (1, 2))
        self.assertEqual(CASES["ar-4x8-4"].tile_counts, (1, 2, 4))
        for c in CASES.values():
            trials = c.trials("extended")
            self.assertEqual(trials[: len(c.trials("wide"))], c.trials("wide"))
            self.assertEqual(len(trials), len({t.name for t in trials}))
            for t in trials:
                b, k = t.buf, t.tiles
                cfg = documents(c, *t.args("extended"))
                if t.width:
                    self.assertEqual(cfg["sketch"]["solver"]["channel_candidates"], [t.width])
                    self.assertEqual(cfg["atom"]["strategies"]["symmetric_sketch"], t.strategy)
                run, s = cfg["runtime"], cfg["sketch"]
                size = s["hyperparameters"]["slice_size_bytes"]
                self.assertGreaterEqual(size, 128 << 10)
                for factor in s["repair"]["refinement_factors"]:
                    self.assertGreaterEqual(size // factor, 128 << 10)
                self.assertEqual(size * (k if c.op == "ag" else k * 8), c.total)
                self.assertEqual(c.total * (c.ranks if c.op == "ag" else 1), c.mib * M)
                self.assertLessEqual(b, c.cap)
                self.assertEqual(int(run["environment"]["NCCL_BUFFSIZE"]), b * M)
                self.assertLessEqual(set(s["solver"]["channel_candidates"]), {1, 2, 4, 8})
                self.assertNotIn("mlx5_bond_0", run["environment"]["NCCL_IB_HCA"])
                self.assertEqual(s["calibration"]["granularity"], "per_link")
                self.assertTrue(s["symbolic"]["enabled"] and s["trace_and_measure"]["enabled"])
                self.assertEqual([r["device"] for r in run["rank_map"]], list(range(8)) * c.nodes)
                self.assertLessEqual(run["xml_size_range"]["min_bytes"], c.mib * M)
                self.assertGreater(run["xml_size_range"]["max_bytes"], c.mib * M)
                if size > b * M // 2:
                    self.assertEqual(s["calibration"]["round_calibration"], "grouped")
                    self.assertEqual(
                        s["calibration"]["round_reference"],
                        "bracketed" if size == b * M else "repeated",
                    )

    def test_contention(self):
        for n in (2, 4):
            links = {(x["src"], x["dst"]): x for x in topology(n)["directed_links"]}
            self.assertEqual(len(links), n * 56 + n * (n - 1) * 8)
            self.assertEqual(links[0, 8]["resources"], links[1, 9]["resources"])
            self.assertFalse(set(links[0, 8]["resources"]) & set(links[8, 0]["resources"]))
            self.assertNotIn((0, 9), links)
            self.assertEqual(links[0, 7]["resources"][0], links[0, 2]["resources"][0])


def fixture(c, mode, bw=10.0):
    w, n, v = rank.MODES[mode]
    size = c.mib * M
    z = "0" if v else "N/A"
    op = "none" if c.op == "ag" else "sum"
    return (
        f"# nThread 1 nGpus 1 minBytes {size} maxBytes {size} step: 1(buff) warmup iters: {w} "
        f"iters: {n} agg iters: 1 validation: {v} graph: 0\n"
        f"{size} {c.total // 4} float {op} -1 100 77 99 {z} {size / (1000 * bw)} {bw:.2f} 17.25 {z}\n"
        "# Out of bounds values : 0 OK\n"
    )


class Timing(unittest.TestCase):
    def test_fields(self):
        for c in CASES.values():
            for mode in rank.MODES:
                row = fixture(c, mode)
                self.assertEqual(bench.parse(row, c, mode)["algbw"], 10)
                for bad in (
                    row + row,
                    row.replace("10.00 17.25", "17.25 10.00"),
                    row.replace("OK", "FAILED"),
                    row.replace("float", "half"),
                ):
                    with self.assertRaises(ValueError):
                        bench.parse(bad, c, mode)
            with self.assertRaises(ValueError):
                bench.parse(fixture(c, "check").replace("17.25 0", "17.25 1"), c, "check")

    def test_only_real_dispatch(self):
        c = CASES["ag-2x8-64"]
        text = (
            f"Connected 1 MSCCL algorithms\nParsed MSCCL Algorithm foo.xml successfully.\n"
            f"NCCL_BUFFSIZE set by environment to {4 * M}.\nNCCL_IB_HCA set to {NETWORK}\n"
            f"NCCL_PROTO set by environment to Simple\nUsing network IB\nNET/IB : Using {NETWORK} RoCE\n"
            "rank 9 nranks 16 cudaDev 1 busId 123 - Init COMPLETE\n"
            + f"TRACE {64 * M} Bytes -> Algo 2 proto 2 time 0.00\n"
            * 5
        )
        self.assertEqual(rank.audit(text, c, "check", 4, "foo.xml", 9), 5)
        for bad in (
            text.replace("Algo 2", "Algo 1"),
            text.replace("network IB", "network Socket"),
            text.replace("rank 9", "rank 0"),
            text.replace("foo", "bar"),
            text + "NCCL WARN",
        ):
            with self.assertRaises(ValueError):
                rank.audit(bad, c, "check", 4, "foo.xml", 9)

    def test_table(self):
        records = {n: dict(initial=[9.0, 8.0, 11.0], final=[6.0, 12.0, 7.0]) for n in CASES}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.csv"
            bench.output_csv(p, records)
            with p.open(newline="") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 25)
            self.assertEqual(rows[0], bench.HEADER)
            self.assertEqual(rows[1], ["ag-2x8", "4194304", "9.0", "7.0", "0.78 "])
            self.assertEqual(rows[-1][0:2], ["ar-4x8", "2147483648"])
            del records["ag-2x8-4"]
            with self.assertRaises(ValueError):
                bench.output_csv(p, records)


def event():
    return dict(
        src=0,
        dst=8,
        op="f",
        channel=1,
        ready=0,
        start=1,
        end=3,
        bytes=2 * M,
        segments=[],
        **{"pass": 0},
    )


class Grid(unittest.TestCase):
    def test_area(self):
        row = event()
        self.assertEqual(grid.integrate([row], 240)[0, 8][:4], [2.0, 1.5, 0.5, 0.0])
        row.update(segments=[[1, 2, M / 2], [2, 3, 1.5 * M]])
        with self.assertRaises(ValueError):
            grid.integrate([row], 240)

    def test_grid_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "2x8-AG.csv"
            data = {
                key: dict(events=[event()], end_us=240, evidence_kind=grid.SOURCE)
                for key in grid.FIELDS
            }
            data["measured_final"]["end_us"] = 180
            case = CASES["ag-2x8-64"]
            grid.grid(path, case, data)
            links, cut, values, constants, end = plot.load(path)
            self.assertEqual((len(links), cut, end), (113, 112, 0.24))
            self.assertEqual(constants, (0.24, 0.18, 2, 0.5))
            self.assertEqual(links[-1], (0, 8))
            self.assertEqual(values[0][-240:-237], [2.0, 1.5, 0.5])
            self.assertEqual(len(grid.HEADER), 13)
            self.assertFalse(any(k.startswith("model_") for k in grid.HEADER))
            copy = plot.compatible_csv(path, path.parent / "compat")
            self.assertEqual(plot.compatible_csv(path, path.parent / "compat"), copy)
            self.assertEqual(plot.load(copy), (links, cut, values, constants, end))
            with copy.open() as f:
                first = next(csv.DictReader(f))
                self.assertEqual(list(first), grid.LEGACY_HEADER)
                self.assertTrue(all(first[k] == "" for k in grid.LEGACY_MODEL))
            copy.write_text(copy.read_text().replace(",,,,,", ",1,,,,", 1))
            with self.assertRaisesRegex(ValueError, "mixed model"):
                plot.load(copy)
            with self.assertRaisesRegex(ValueError, "scale does not match"):
                plot.load(self.alter_scale(path))
            with self.assertRaises(ValueError):
                grid.grid(path, case, dict(data, model_initial=data["measured_initial"]))
            with self.assertRaises(ValueError):
                grid.grid(path, CASES["ag-2x8-16"], data)
            data["measured_initial"]["events"].append(event())
            with self.assertRaises(ValueError):
                grid.grid(path, case, data)
            data["measured_initial"]["events"].pop()
            data["measured_initial"]["evidence_kind"] = "simulation"
            with self.assertRaises(ValueError):
                grid.grid(path, case, data)

    @staticmethod
    def alter_scale(path):
        path.write_text(path.read_text().replace(",2,0.5\n", ",10,0.5\n"))
        return path


class FullReport(unittest.TestCase):
    """No on-site access or private checkout. Exercise the complete report contract."""

    @staticmethod
    def fake_pair(task, name):
        return read(task.dir / name / "pair.json")

    @staticmethod
    def sample(task, base, name, side, mode):
        case = task.c
        root = task.dir / base / name / side
        if (root / "result.json").exists():
            return read(root / "result.json")["values"]["algbw"]
        root.mkdir(parents=True)
        token = uuid.uuid4().hex
        bw = SIZES.index(case.mib) + 10
        if side == "initial":
            bw -= 2
        if mode == "report":
            bw += 0.10
        key = min(4, max(case.tile_counts))
        if task.profile == "wide" or (
            task.profile == "extended" and name != f"b2-k{key}-rail-c{key}"
        ):
            bw *= 0.2
        text = fixture(case, mode, bw)
        path = root / (token + ".txt")
        path.write_text(text)
        item = task.pair(name)
        receipt = dict(
            token=token,
            sha=sha(path),
            values=bench.parse(text, case, mode),
            binding=dict(
                case=case.name,
                side=side,
                mode=mode,
                buf=item["buf"],
                xml=item["sides"][side]["xml"],
            ),
            ranks={str(i): 5 if mode == "check" else 0 for i in range(case.ranks)},
        )
        write(root / "result.json", receipt)
        return receipt["values"]["algbw"]

    @staticmethod
    def prepare(task):
        for name, trial in task.trials.items():
            path = task.dir / name
            if (path / "pair.json").exists():
                continue
            path.mkdir(parents=True)
            sides = {}
            for side in ("initial", "final"):
                xml = path / (side + ".xml")
                xml.write_text(task.c.name + side + name)
                aux = path / (side + ".sidecar.json")
                aux.write_text("{}")
                sides[side] = dict(
                    xml=sha(xml),
                    sidecar=sha(aux),
                    channels=4,
                    chunks=trial.tiles,
                    step_bytes=1,
                    passes=1,
                    model_us=200.0,
                    coverage="fixture",
                    unmeasured_modes=0,
                )
            write(
                path / "pair.json",
                dict(
                    buf=trial.buf,
                    sides=sides,
                    model="m",
                    model_sha="fixture",
                    rounds=1,
                    changed=True,
                ),
            )

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        ref = {c.name: f"{10 + SIZES.index(c.mib)}.00" for c in CASES.values()}
        digest = hashlib.sha256(targets.canonical(ref).encode()).hexdigest()
        write(self.folder / "reference.json", ref)
        for p in (
            patch("builtins.print"),
            patch.object(targets, "DIGEST", digest),
            patch.object(Task, "pair", FullReport.fake_pair),
            patch.object(Task, "time", FullReport.sample),
        ):
            p.start()
            self.addCleanup(p.stop)

    def heat_fixture(self, task):
        c = task.c
        _, _, _, identity = task.checked_benchmark()
        csvpath = task.session / "热图" / f"{c.nodes}x8-{c.op.upper()}.csv"
        info = grid.grid(
            csvpath,
            c,
            {
                key: dict(events=[event()], end_us=240, evidence_kind=grid.SOURCE)
                for key in grid.FIELDS
            },
        )
        capture = task.session / "events" / c.name
        binding.bind(capture / "binding.json", identity)
        for s, digest in identity["xml"].items():
            for i in range(5):
                write(
                    capture / f"{s}-{i}.json",
                    dict(
                        uuid=digest,
                        repeat=i,
                        capture=f"{s}-{i}",
                        evidence_kind=grid.SOURCE,
                        events=[event()],
                        end_us=238 + i,
                        max_clock_error_us=0,
                        uncertain_inter=0,
                        binding_sha=sha(capture / "binding.json"),
                    ),
                )
        write(
            capture / "audit.json",
            dict(
                csv_sha=sha(csvpath),
                **info,
                binding=identity,
                captures=binding.captures(capture, identity),
            ),
        )
        return identity

    def test_pilot(self):
        t = Task(self.folder, CASES["ag-2x8-64"], "pilot", {})
        self.prepare(t)
        t.race()
        self.assertTrue(run.choose([t]))
        with self.assertRaises(FileNotFoundError):
            t.checked_benchmark()
        t.bench()
        identity = self.heat_fixture(t)
        binding.check_heat(self.folder, t.c, identity)
        with self.assertRaises(ValueError):
            binding.check_heat(self.folder, t.c, {**identity, "buffer_bytes": 1})
        trace = self.folder / "events" / t.c.name / "initial-4.json"
        write(trace, dict(read(trace), uuid="other"))
        with self.assertRaises(ValueError):
            binding.check_heat(self.folder, t.c, identity)
        (t.select_path.parent / "final.xml").write_text("different")
        with self.assertRaises(ValueError):
            t.checked_benchmark()

    def test_extend_only_when_infeasible(self):
        tasks = run.group_tasks(Task(self.folder, CASES["ag-2x8-64"], "wide", {}))
        for t in tasks:
            self.prepare(t)

        def execute(task, phase):
            if phase == "solve":
                self.prepare(task)
            else:
                task.race()

        run.run_selection(tasks, execute)
        self.assertFalse(read(tasks[0].decision_path)["winners"])
        trial = run.active_task(self.folder, tasks[0].c, "wide", {})
        self.assertEqual(trial.profile, "extended")
        self.assertEqual(trial.selected()[0], "b2-k2-rail-c2")
        trial.bench()
        trial.checked_benchmark()
        run.run_selection(tasks, execute)
        self.assertEqual(trial.selected()[0], "b2-k2-rail-c2")

    def test_unattainable(self):
        tasks = run.group_tasks(Task(self.folder, CASES["ag-4x8-64"], "standard", {}))
        for t in tasks:
            self.prepare(t)

        def execute(task, phase):
            task.race()

        reference = read(self.folder / "reference.json")
        reference = {n: f"{float(v) + 20:.2f}" for n, v in reference.items()}
        write(self.folder / "reference.json", reference)
        with patch.object(
            targets, "DIGEST", hashlib.sha256(targets.canonical(reference).encode()).hexdigest()
        ):
            with self.assertRaises(SystemExit):
                run.run_selection(tasks, execute)
        self.assertFalse(any(t.select_path.exists() for t in tasks))

    def test_controller_sequence(self):
        import sys

        base = self.folder
        write(base / "manifest.json", {})
        folder = base / "runs/main"
        ref = read(base / "reference.json")
        calls = []

        def observe(task, *, reuse):
            calls.append((task.c.name, reuse))
            FullReport.prepare(task)

        with (
            patch.object(run, "BASE", base),
            patch.object(run, "addresses", return_value={}),
            patch.object(targets, "load", return_value=ref),
            patch.object(site, "controller"),
            patch.object(site, "check_files"),
            patch.object(site, "ready", return_value={}),
            patch.object(site, "mpi_test"),
            patch.object(Task, "solve", observe),
            patch.object(Task, "heat", lambda t: self.heat_fixture(t)),
        ):
            for phase in ("all", "assess", "export"):
                with patch.object(sys, "argv", ["repair.run", phase, "--profile", "standard"]):
                    run.main()
                self.assertTrue(read(folder / "修复/assessment.json")["passed"])
                self.assertFalse((base / "in-progress.json").exists())
            ordered = sorted(CASES.values(), key=lambda c: (c.op, c.mib, -c.nodes))
            self.assertEqual(calls, [(c.name, True) for c in ordered])
            with patch.object(
                sys,
                "argv",
                [
                    "repair.run",
                    "solve",
                    "--profile",
                    "pilot",
                    "--case",
                    "ag-2x8-64",
                    "--session",
                    "cold",
                    "--fresh-calibration",
                ],
            ):
                run.main()
            self.assertEqual(calls[-1], ("ag-2x8-64", False))
        self.assertEqual(len(list(folder.glob("events/*/binding.json"))), 4)
        self.assertEqual(len(list(folder.glob("cases/*/selected/*.xml"))), 48)

    def test_reused_receipt(self):
        t = Task(self.folder, CASES["ar-2x8-64"], "pilot", {})
        self.prepare(t)
        t.race()
        run.choose([t])
        t.bench()
        name = next(iter(t.trials))
        path = t.dir / "formal" / "0" / name / "final"
        race = read(t.dir / "race-0" / name / "final" / "result.json")
        report = read(path / "result.json")
        (path / (report["token"] + ".txt")).rename(path / (race["token"] + ".txt"))
        write(path / "result.json", dict(report, token=race["token"]))
        with self.assertRaisesRegex(ValueError, "reused launch"):
            t.checked_benchmark()

    def test_export(self):
        folder = self.folder
        tasks = [Task(folder, c, "standard", {}) for c in CASES.values()]
        for t in tasks:
            self.prepare(t)
        run.run_selection(tasks, lambda t, phase: t.race())
        for task in tasks:
            task.bench()
            if task.c.mib == 64:
                self.heat_fixture(task)
        outcome = export(folder, "standard")
        self.assertTrue(outcome["passed"])
        self.assertEqual(outcome["counts"], dict(near=24, initial_up=20, final_up=20))
        self.assertEqual(len(plain.lines(folder / "修复" / "修复前后algbw.csv")), 25)
        self.assertEqual(len((folder / "selection.csv").read_text().splitlines()), 49)
        with (folder / "修复" / "A100-comparison.csv").open() as f:
            rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 24)
            self.assertEqual(rows[0]["final_GBs"], "10.1")
            self.assertEqual(rows[0]["race_final_GBs"], "10.0")
        first = tasks[0].dir
        for base in ("formal/check", "race-1"):
            path = first / base / tasks[0].selected()[0] / "initial" / "result.json"
            record = read(path)
            for bad in (
                {**record, "sha": "bad"},
                {**record, "ranks": {}},
                {**record, "ranks": dict(record["ranks"], **{"0": 3})},
            ):
                write(path, bad)
                with self.assertRaises(ValueError):
                    export(folder, "standard")
            write(path, record)
        decision = tasks[0].decision_path
        data = read(decision)
        data["winners"][tasks[0].c.name] = "b4-k16"
        write(decision, data)
        with self.assertRaises(ValueError):
            tasks[0].selected()
        with self.assertRaises(ValueError):
            export(folder, "pilot")


if __name__ == "__main__":
    unittest.main()

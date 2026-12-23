"""No network, no GPU, no benchmark data. Fixtures use simple arithmetic."""

import csv
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from repair import bench, grid, plain, plot, rank, site
from repair.plan import CASES, NETWORK, M, documents, read, sha, topology, write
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
        self.assertEqual(sum(len(c.trials("wide")) for c in CASES.values()), 216)
        for c in CASES.values():
            for b, k in c.trials("wide"):
                cfg = documents(c, b, k)
                run, s = cfg["runtime"], cfg["sketch"]
                size = s["hyperparameters"]["slice_size_bytes"]
                self.assertEqual(size * (k if c.op == "ag" else k * 8), c.total)
                self.assertEqual(c.total * (c.ranks if c.op == "ag" else 1), c.mib * M)
                self.assertLessEqual(b, c.cap)
                self.assertEqual(int(run["environment"]["NCCL_BUFFSIZE"]), b * M)
                self.assertLessEqual(set(s["solver"]["channel_candidates"]), {2, 4, 8})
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


def fixture(c, mode):
    w, n, v = rank.MODES[mode]
    size = c.mib * M
    z = "0" if v else "N/A"
    op = "none" if c.op == "ag" else "sum"
    return (
        f"# nThread 1 nGpus 1 minBytes {size} maxBytes {size} step: 1(buff) warmup iters: {w} "
        f"iters: {n} agg iters: 1 validation: {v} graph: 0\n"
        f"{size} {c.total // 4} float {op} -1 100 77 99 {z} {size / 10000} 10.00 17.25 {z}\n"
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

    def test_selection_and_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Task(Path(tmp), CASES["ar-2x8-64"], "standard", {})
            values = {"b16-k8": 3.0, "b16-k4": 7.0, "b16-k16": 5.0}
            for name in values:
                p = t.dir / name
                p.mkdir(parents=True)
                for f in [
                    "pair.json",
                    "initial.xml",
                    "final.xml",
                    "initial.sidecar.json",
                    "final.sidecar.json",
                ]:
                    (p / f).write_text(name)
            t.pair = lambda name: dict(buf=16, sides={}, changed=True)
            t.time = lambda root, name, side, mode: values[name] if mode == "race" else 11.0
            t.select()
            self.assertEqual(t.selected()[0], "b16-k4")
            t.bench()
            self.assertEqual(read(t.dir / "result.json")["values"]["final"], [11.0, 11.0, 11.0])
            (t.dir / "b16-k4" / "pair.json").write_text("changed")
            with self.assertRaises(ValueError):
                t.selected()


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
        self.assertEqual(grid.integrate([row], 240)[0, 8][:4], [2.0, 1.75, 0.75, 0.0])
        row.update(segments=[[1, 2, M]])
        with self.assertRaises(ValueError):
            grid.integrate([row], 240)

    def test_grid_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "2x8-AG.csv"
            data = {key: dict(events=[event()], end_us=240) for key in grid.FIELDS}
            grid.grid(path, CASES["ag-2x8-64"], data)
            links, cut, values, constants, end = plot.load(path)
            self.assertEqual((len(links), cut, end), (113, 112, 0.24))
            self.assertEqual(links[-1], (0, 8))
            self.assertEqual(values[0][-240:-237], [2.0, 1.5, 0.5])
            data["measured_initial"]["events"][0]["channel"] = 0
            with self.assertRaises(ValueError):
                grid.grid(path, CASES["ag-2x8-64"], data)


class FullReport(unittest.TestCase):
    """No on-site access or private checkout. Exercise the complete report contract."""

    @staticmethod
    def fake_pair(task, name):
        return read(task.dir / name / "pair.json")

    @staticmethod
    def sample(task, base, name, side, mode):
        case = task.c
        root = task.dir / base / name / side
        root.mkdir(parents=True)
        token = uuid.uuid4().hex
        text = fixture(case, mode)
        path = root / (token + ".txt")
        path.write_text(text)
        item = task.pair(name)
        receipt = dict(
            token=token,
            sha=sha(path),
            values=bench.parse(text, case, mode),
            binding=dict(
                case=case.name, side=side, mode=mode, buf=item["buf"], xml=item["sides"][side]["xml"]
            ),
            ranks={str(i): 5 if mode == "check" else 0 for i in range(case.ranks)},
        )
        write(root / "result.json", receipt)
        return receipt["values"]["algbw"]

    @patch("builtins.print")
    @patch.object(Task, "pair", fake_pair.__func__)
    @patch.object(Task, "time", sample.__func__)
    def test_export(self, _out):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for c in CASES.values():
                task = Task(folder, c, "standard", {})
                for name, (buf, k) in task.trials.items():
                    path = task.dir / name
                    path.mkdir(parents=True)
                    sides = {}
                    for side in ("initial", "final"):
                        xml = path / (side + ".xml")
                        xml.write_text(c.name + side + name)
                        (path / (side + ".sidecar.json")).write_text("{}")
                        sides[side] = dict(
                            xml=sha(xml),
                            channels=4,
                            chunks=k,
                            step_bytes=1,
                            passes=1,
                            model_us=200.0,
                            coverage="fixture",
                            unmeasured_modes=0,
                        )
                    write(
                        path / "pair.json",
                        dict(buf=buf, sides=sides, model="m", rounds=1, changed=True),
                    )
                task.select()
                task.bench()
                if c.mib == 64:
                    csvpath = folder / "热图" / f"{c.nodes}x8-{c.op.upper()}.csv"
                    grid.grid(
                        csvpath, c, {key: dict(events=[event()], end_us=240) for key in grid.FIELDS}
                    )
                    capture = folder / "events" / c.name
                    sides = task.selected()[1]["sides"]
                    for s in sides:
                        write(capture / (s + "-2.json"), dict(uuid=sides[s]["xml"]))
                    write(
                        capture / "audit.json",
                        dict(
                            csv_sha=sha(csvpath), model="m", captures={s: dict(chosen=2) for s in sides}
                        ),
                    )
            export(folder, "standard")
            self.assertEqual(len(plain.lines(folder / "修复" / "修复前后algbw.csv")), 25)
            self.assertEqual(len((folder / "selection.csv").read_text().splitlines()), 49)
            first = folder / "cases" / "ag-2x8-4"
            for base in ("formal/check", "race-1"):
                path = first / base / "b4-k8" / "initial" / "result.json"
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
            with self.assertRaises(ValueError):
                export(folder, "pilot")


if __name__ == "__main__":
    unittest.main()

"""No measured performance values are used as expected outputs in these tests."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from repair import latency
from repair import latency_data as ld
from repair import latency_report as lr
from repair import survey_data as sd
from repair import survey_run as run
from repair import survey_worker as worker
from repair.plan import CASES, SIZES, M


def fixture(case):
    lines = [
        f"# nThread 1 nGpus 1 minBytes {4 * M} maxBytes {2048 * M} step: 2(factor) warmup iters: 10 iters: 20 agg iters: 1 validation: 0 graph: 0"
    ]
    for m in worker.SWEEP:
        d = m * M
        lines.append(
            f"{d} {worker.Point(case.op, case.ranks, m).total // 4} float {'none' if case.op == 'ag' else 'sum'} -1 {d / 10000} 10 8 N/A {d / 20000} 20 16 N/A"
        )
    lines.append("Out of bounds values : 0 OK")
    lines.extend(f"SV_OK tok {i} 0" for i in range(case.ranks))
    return "\n".join(lines)


class Latency(unittest.TestCase):
    def test_release(self):
        items, jobs, roles, pilot = ld.release()
        self.assertEqual((len(items), len(jobs), len(roles)), (86, 320, 80))
        self.assertEqual(sum(int(r["adopted"]) for r in jobs), 159)
        self.assertEqual(
            sum(r["reused"] == "0" for r in items.values() if r["source"] == "latency"), 67
        )
        self.assertEqual(len({i for i in pilot if items[i]["group"].endswith("2x8")}), 35)
        self.assertEqual(len({r["sha256"] for r in items.values()}), len(items))
        self.assertEqual({int(items[k]["channels"]) for k in roles}, {1, 2, 4, 8})
        for r in jobs:
            if r["case"].endswith("-4"):
                self.assertLessEqual({r["initial"], r["final"]}, pilot)

    def test_tier_and_scope(self):
        args = SimpleNamespace(
            groups=["ag-2x8", "ar-2x8"], ids=None, limit=0, tier="pilot", placements=["23"]
        )
        _, _, active, placements = latency.selection(args)
        todo = list(
            run.work(
                active,
                args.groups,
                args.both,
                args.available,
                "all",
                {},
                False,
                placements=placements,
            )
        )
        self.assertEqual((len(todo), placements), (35, {"23"}))
        self.assertTrue(all(code == "23" for _, code, _ in todo))
        args.placements = ["0123"]
        with self.assertRaises(ValueError):
            latency.selection(args)

    def test_true_paired_readings(self):
        for c in CASES.values():
            s = fixture(c)
            vals = worker.parse(s, c, "race", "tok", paired=True)
            self.assertEqual((vals[16]["algbw"], vals[16]["oop"]), (20, 10))
            with self.assertRaises(ValueError):
                worker.parse(s.replace(" 10 8 N/A", " 99 8 N/A"), c, "race", "tok", paired=True)

    def test_fixed_end_to_end(self):
        items, _, _, _ = ld.release()
        case = CASES["ar-2x8-16"]
        cfg = {"protocol": ld.PROTOCOL, "buffers": "cap", "orders": "both", "fixed_mib": "16"}
        item = items["V220"]
        inventory = {host: {"host": host, "ids": "abc"} for host in worker.machines("23")}

        def mpi(c, code, inv, args):
            self.assertEqual((c, code, inv), (case, "23", inventory))
            self.assertEqual(args[-1], "fixed")
            check = args[1] == "check"
            w, n, v = worker.rank.MODES[args[1]]
            d = case.mib * M
            marker = 0 if check else "N/A"
            header = f"# nThread 1 nGpus 1 minBytes {d} maxBytes {d} step: 1048576(bytes) warmup iters: {w} iters: {n} agg iters: 1 validation: {v} graph: 0"
            table = f"{d} {case.total // 4} float sum -1 {d / 20000} 20 30 {marker} {d / 10000} 10 15 {marker}"
            text = "\n".join(
                [
                    header,
                    table,
                    "Out of bounds values : 0 OK",
                    *(f"SV_OK {args[4]} {i} {5 if check else 0}" for i in range(case.ranks)),
                ]
            )
            return SimpleNamespace(stdout=text, returncode=0)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(run, "ACTIVE", Path(tmp) / "active.csv"),
            patch.object(run, "staged", lambda token: Path(tmp) / (token + ".xml")),
            patch.object(run.site, "ready", return_value=inventory),
            patch.object(run.site, "parallel"),
            patch.object(run.site, "worker", return_value=True),
            patch.object(run, "mpi", side_effect=mpi),
        ):
            folder = Path(tmp)
            sd.save(folder / "hosts.csv", inventory.values())
            for r in range(6):
                run.attempt(folder, cfg, item, "23", inventory, inventory, r)
            data = run.journal(folder, cfg, items=items)
            lr.report(folder, cfg, data)
            (row,) = sd.read_csv(folder / "points.csv")
            self.assertEqual(
                (row["mib"], row["ip_peak"], row["oop_at_peak"]), ("16", "10.0", "20.0")
            )
            self.assertNotIn("bw4", data[("V220", "23")][0])
            self.assertEqual(len(sd.read_csv(folder / "winners.csv")), 1)
            self.assertFalse(run.ACTIVE.exists())
            with self.assertRaises(ValueError):
                run.journal(folder, dict(cfg, fixed_mib="4"), items=items)

    def test_compatibility_without_memfd(self):
        with (
            patch.object(worker, "os", SimpleNamespace(dup=os.dup)),
            patch.object(worker, "tempfile") as tmp,
        ):
            tmp.TemporaryFile.side_effect = lambda **_kwargs: tempfile.TemporaryFile()  # noqa: SIM115
            with os.fdopen(worker.anonymous_file("case"), "w+b") as f:
                f.write(b"abc")
                f.seek(0)
                self.assertEqual(f.read(), b"abc")

    def test_monotone_is_measured_only(self):
        def point(x):
            return {"ip_peak": x, "meets_V": 0, "meets_S": 0}

        a = {m: [point(i + 1)] for i, m in enumerate(SIZES)}
        a[4].append(point(8))
        self.assertEqual([r["ip_peak"] for r in lr.monotone(a)], list(range(1, 7)))
        a[4] = [point(2)]
        self.assertEqual(lr.monotone(a), [])

    def test_report_same_round_and_repair_link(self):
        _, jobs, _, _ = ld.release()
        job = next(j for j in jobs if j["case"] == "ag-2x8-4" and j["adopted"] == "1")

        def trials(base):
            return [
                dict(
                    status="OK",
                    round=str(i),
                    **{f"bw{m}": base + x for m in SIZES},
                    **{f"oop{m}": 100 - i for m in SIZES},
                )
                for i, x in enumerate([1000, 1, 2, 5, 4, 3])
            ]

        data = {(job["initial"], "23"): trials(5), (job["final"], "23"): trials(10)}
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            lr.report(folder, {"buffers": "cap"}, data)
            w = sd.read_csv(folder / "winners.csv")
            self.assertEqual(len(w), 6)
            self.assertEqual(
                (w[0]["id"], w[0]["ip_peak"], w[0]["oop_at_peak"]), (job["final"], "15.0", "97.0")
            )
            pairs = [r for r in sd.read_csv(folder / "pairs.csv") if r["job"] == job["job"]]
            self.assertEqual(len(pairs), 6)
            self.assertEqual(float(pairs[0]["peak_ratio"]), 1.5)


if __name__ == "__main__":
    unittest.main()

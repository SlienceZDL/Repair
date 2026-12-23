"""Pure offline reference ingestion, path optimality and independent acceptance tests."""

import hashlib
import itertools
import random
import tempfile
import unittest
from argparse import Namespace
from math import prod
from pathlib import Path
from unittest.mock import patch

from repair import bench, compare, run, selection, targets
from repair.plan import CASES, SIZES, read


class Reference(unittest.TestCase):
    @staticmethod
    def markdown():
        lines = []
        for op in ("AllGather", "AllReduce"):
            for n in (2, 4):
                lines += [
                    f"## {op} — {n}×8",
                    "| size | VeriCCL/NCCL | VeriCCL algbw | NCCL algbw |",
                    "| --- | ---: | ---: | ---: |",
                ]
                for i, s in enumerate(SIZES):
                    d = f"{s} MiB" if s < 1024 else f"{s // 1024} GiB"
                    lines.append(f"| {d} | 3× | {10 + i}.00 | 0.1 |")
        return "\n".join(lines)

    def test_extract(self):
        table = self.markdown()
        data = targets.extract(table)
        self.assertEqual(data["ag-2x8-4"], "10.00")
        self.assertEqual(data["ar-4x8-2048"], "15.00")
        text = targets.canonical(data)
        with patch.object(targets, "DIGEST", hashlib.sha256(text.encode()).hexdigest()):
            self.assertEqual(targets.decode(text), data)
            for bad in [text + text, text.replace("11.00", "11.01"), text.replace("10.00", "nan")]:
                with self.assertRaises(ValueError):
                    targets.decode(bad)
        for bad in (
            table + table,
            table.replace("1 GiB", "1 GB"),
            table.replace("4 MiB |", "16 MiB |"),
            table.replace("VeriCCL algbw", "NCCL algbw"),
            table.rsplit("\n", 1)[0],
        ):
            with self.assertRaises(ValueError):
                targets.extract(bad)

    def test_band(self):
        for v in (9.5, 10.0, 10.5):
            self.assertTrue(targets.near(v, "10.00"))
        for v in (9.4999, 10.5001):
            self.assertFalse(targets.near(v, "10.00"))

    @patch("builtins.print")
    def test_local_comparison(self, _out):
        data = targets.extract(self.markdown())
        digest = hashlib.sha256(targets.canonical(data).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.object(targets, "DIGEST", digest):
            md = Path(tmp) / "table.md"
            md.write_text(self.markdown())
            out = Path(tmp) / "修复前后algbw.csv"
            results = {
                n: dict(initial=[float(v) - 1] * 3, final=[float(v)] * 3) for n, v in data.items()
            }
            bench.output_csv(out, results)
            self.assertTrue(compare.compare(md, out))
            results["ag-2x8-64"]["initial"] = [10.0] * 3
            bench.output_csv(out, results)
            self.assertFalse(compare.compare(md, out))

    def test_case_contract(self):
        args = Namespace(action="select", profile="wide", case=["ag-2x8-64"], nodes=None)
        with self.assertRaises(ValueError):
            run.cases_for(args)
        args.case = [f"ag-2x8-{s}" for s in SIZES]
        self.assertEqual(len(run.cases_for(args)), 6)
        args.action = "heat"
        with self.assertRaises(ValueError):
            run.cases_for(args)
        args.case = None
        self.assertEqual(len(run.cases_for(args)), 4)
        self.assertTrue(all(c.mib == 64 for c in run.cases_for(args)))


class Curves(unittest.TestCase):
    def setUp(self):
        self.g = "ar-2x8"
        self.cases = [c.name for c in selection.group_cases(self.g)]
        self.goal = {c: 100 + i for i, c in enumerate(self.cases)}

    def test_greedy_dead_end_and_equality(self):
        points = {c: {"plain": (10 + i, 100 + i)} for i, c in enumerate(self.cases)}
        points[self.cases[0]].update(faster=(11, 101), too_fast=(9, 107))
        choice = selection.optimize(self.g, points, self.goal)
        self.assertEqual(list(choice["winners"].values()), ["plain"] * 6)
        self.assertEqual(choice["diagnostics"][self.cases[0]]["fastest"], "too_fast")
        for last in ((14, 105), (15, 104), (15, 99), (15, 111)):
            points[self.cases[-1]] = {"plain": last}
            self.assertFalse(selection.optimize(self.g, points, self.goal)["winners"])

    def test_optimum_matches_exhaustive_search(self):
        rng = random.Random(123)
        for _ in range(80):
            points = {
                c: {
                    "first": (80 + i, 100 + i),
                    "alt": (80 + i + rng.randrange(-3, 4), 100 + i + rng.randrange(-7, 8)),
                    "other": (80 + i + rng.randrange(-3, 4), 100 + i + rng.randrange(-7, 8)),
                }
                for i, c in enumerate(self.cases)
            }
            best, expected = 0, None
            for seq in itertools.product(*points.values()):
                prev = (0, 0)
                values = []
                for c, n in zip(self.cases, seq, strict=True):
                    curr = points[c][n]
                    if not (
                        prev[0] < curr[0]
                        and prev[1] < curr[1]
                        and abs(curr[1] - self.goal[c]) * 100 <= 5 * self.goal[c]
                    ):
                        break
                    values.append(curr[1])
                    prev = curr
                if len(values) == 6 and prod(values) > best:
                    best, expected = prod(values), seq
            got = selection.optimize(self.g, points, self.goal)
            self.assertEqual(tuple(got["winners"].values()), expected)

    @patch("builtins.print")
    def test_holdout_is_not_for_reselection(self, _print):
        records = {}
        reference = {}
        for c in CASES.values():
            i = SIZES.index(c.mib)
            ref = 100 + i
            reference[c.name] = ref
            x = 80 + i
            y = ref
            if c.name == "ag-2x8-16":
                x = 80
            if c.name == "ag-4x8-1024":
                y = 103
            if c.name == "ar-4x8-2048":
                y = 112
            stats = dict(initial=dict(median=x, cv=0), final=dict(median=y, cv=0))
            records[c.name] = (
                "winner",
                dict(buf=4, sides=dict(final=dict(xml="fixture"))),
                stats,
                dict(medians=dict(winner=ref)),
            )
        with tempfile.TemporaryDirectory() as tmp:
            result = selection.report(Path(tmp), reference, records)
            self.assertFalse(result["passed"])
            self.assertEqual(result["counts"], dict(near=23, initial_up=19, final_up=19))
            self.assertEqual(result, read(Path(tmp) / "修复" / "assessment.json"))
            self.assertEqual(
                [r["issues"] for r in result["failures"]],
                [["initial_not_increasing"], ["final_not_increasing"], ["above"]],
            )
            self.assertEqual(records["ar-4x8-2048"][2]["final"]["median"], 112)

    def test_pinned_anchor_shapes(self):
        for case, key in (
            ("ag-2x8-64", "b4-k8-rail-c8"),
            ("ag-4x8-64", "b4-k16-rail-c4"),
            ("ar-2x8-64", "b16-k16-tree-c8"),
        ):
            self.assertIn(key, [t.name for t in CASES[case].trials("wide")])

"""Offline contracts for directed repairs. All speeds in this file are test fixtures."""

import contextlib
import csv
import gzip
import io
import tempfile
import unittest
import uuid
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from test_protocol import fixture

from repair import bench, nic, plain, rank, targets
from repair import nic_catalog as cat
from repair import nic_select as choose
from repair.nicxml import Replay
from repair.plan import CASES, M, read, sha, write
from repair.selection import group_cases


def directed(group):
    return [
        (a, b) for k in cat.catalog()["pairs"] for a, b in [k.split("|")] if a in cat.names(group)
    ]


def small_pair(group):
    return min(
        directed(group), key=lambda pair: sum(cat.catalog()["items"][n]["chunks"] for n in pair)
    )


class CatalogTests(unittest.TestCase):
    def test_delivery(self):
        doc = cat.historical()
        active = cat.catalog()
        self.assertEqual(doc["generator"], sha(cat.ROOT / "synthesis/generate.py"))
        self.assertEqual(doc["patch"], sha(cat.ROOT / "synthesis/symmetric-repair.patch"))
        self.assertEqual(len(cat.prepared()), len(active["items"]))
        self.assertEqual(len({i["sha256"] for i in doc["items"].values()}), len(doc["items"]))
        self.assertEqual(len(list(nic.reporting())), 8)
        for profile, mult in [("cap", 36), ("4", 36), ("16", 36)]:
            self.assertEqual(
                sum(len(list(nic.screening(c, profile))) for c in CASES.values()),
                len(active["items"]) * mult,
            )
        by_case = defaultdict(set)
        by_pair = defaultdict(set)
        with cat.LEDGER.open() as f:
            for r in csv.DictReader(f):
                case = CASES[r["case"]]
                k = cat.key(r["initial"], r["final"])
                by_case[case.name].add(k)
                by_pair[k].add(case.mib)
                self.assertEqual(doc["pairs"][k]["pair_id"], r["pair_id"])
                self.assertLess(float(r["final_model_us"]), float(r["initial_model_us"]))
                self.assertEqual(r["checks"], "valid/valid")
                for side in ("initial", "final"):
                    item = doc["items"][r[side]]
                    self.assertEqual(item["sha256"], r[side + "_sha256"])
                    self.assertEqual(item["group"], case.group)
        self.assertEqual(set(by_pair), set(doc["pairs"]))
        self.assertEqual(set(by_case), set(CASES))
        for k, v in by_pair.items():
            self.assertEqual(sorted(v), doc["pairs"][k]["source_mib"])
        for c in CASES.values():
            self.assertGreaterEqual(len(by_case[c.name]), 10)
            all_names = cat.names(c.group)
            self.assertEqual({active["items"][n]["channels"] for n in all_names}, {1, 2, 4, 8})
            final_names = {b for _, b in directed(c.group)}
            self.assertEqual({active["items"][n]["channels"] for n in final_names}, {1, 2, 4, 8})
            for n in all_names:
                for b in (4, 16):
                    raw, shape = cat.xml(n, c, b)
                    self.assertEqual(raw, cat.original(n))
                    self.assertEqual(
                        shape["passes"] * shape["step_bytes"] * shape["chunks"], c.mib * M
                    )
                    self.assertLessEqual(shape["step_bytes"], b * M // 2)
        with self.assertRaises(ValueError):
            cat.xml("vericcl-ar-4x8-1", CASES["ag-4x8-4"], 4)

    def test_compare_flows(self):
        for g in targets.GROUPS:
            a, b = small_pair(g)
            pool = {}
            c = CASES[g + "-64"]
            p, q = [cat.profile(Replay(cat.xml(x, c, c.cap)[0], c), pool) for x in [a, b]]
            self.assertEqual(cat.compare(p, p)["score"], 1)
            score = cat.compare(p, q)
            self.assertEqual(score, cat.compare(q, p))
            record = cat.catalog()["pairs"][cat.key(a, b)]
            self.assertEqual(score, {k: record[k] for k in score})

    def test_logs(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "test.log"
            p.write_bytes(b"first")
            rank.compress_log(p)
            self.assertFalse(p.exists())
            with gzip.open(p.with_suffix(".log.gz"), "rb") as f:
                self.assertEqual(f.read(), b"first")
            p.write_bytes(b"second")
            with self.assertRaises(FileExistsError):
                rank.compress_log(p)
            self.assertEqual(p.read_bytes(), b"second")


class SelectionTests(unittest.TestCase):
    def test_boundaries(self):
        for op, lo, hi in [("ag", 115, 130), ("ar", 120, 140)]:
            for pct in (lo, hi):
                self.assertTrue(choose.in_band(op, 100, pct))
            for pct in (lo - 0.01, hi + 0.01):
                self.assertFalse(choose.in_band(op, 100, pct))
        c = CASES["ag-2x8-64"]
        b, a = next((x, y) for x, y in directed(c.group) if (y, x) not in directed(c.group))
        block = dict.fromkeys(cat.names(c.group), 50)
        pts = {"4": {**block, a: 105}, "2": {**block, b: 85}}
        self.assertEqual(choose.matches(c, pts, 100)["eligible_pairs"], 0)
        pts["4"][b] = 85
        self.assertEqual(choose.matches(c, pts, 100)["eligible_pairs"], 1)
        pts["4"][a], pts["4"][b] = 85, 105
        self.assertEqual(choose.matches(c, pts, 100)["eligible_pairs"], 0)
        # Neither reverse directions nor otherwise plausible independent baselines qualify.
        with self.assertRaises(ValueError):
            choose.matches(c, {"4": {a: 100, b: 85}}, 100)

    def test_global_choice(self):
        group = "ag-2x8"
        cases = group_cases(group)
        parents = defaultdict(list)
        for x, y in directed(group):
            parents[y].append(x)
        a = next(n for n, v in parents.items() if len(v) >= 2)
        b, c = sorted(parents[a], key=lambda x: -cat.catalog()["pairs"][cat.key(x, a)]["score"])[:2]
        ref = {k.name: 100 + i for i, k in enumerate(cases)}
        pts = {
            k.name: {
                "4": {
                    **dict.fromkeys(cat.names(group), 10),
                    a: 100 + i,
                    b: 86 if not i else 80 + i,
                    c: 79 + i,
                }
            }
            for i, k in enumerate(cases)
        }
        r = choose.optimize(group, pts, ref)
        self.assertEqual(r["selected"][cases[0].name]["initial"], c)
        self.assertEqual(r["selected"][cases[1].name]["initial"], b)
        pts[cases[2].name]["4"][a] = 99
        r = choose.optimize(group, pts, ref)
        self.assertEqual(r["selected"], {})
        self.assertEqual(r["report"][cases[2].name]["status"], "order")
        pts[cases[2].name]["4"][a] = 140
        r = choose.optimize(group, pts, ref)
        self.assertEqual(r["report"][cases[2].name]["status"], "reference")
        r = choose.optimize(group, pts, ref, "fastest")
        self.assertEqual(r["selected"][cases[2].name]["y"], 140)

    def test_fastest_never_promotes_an_initial_only_and_can_cross_sizes(self):
        for g in targets.GROUPS:
            edges = directed(g)
            never = next(n for n in cat.names(g) if all(n != z for _, z in edges))
            point = CASES[g + "-64"]
            a, b = next(
                (x, y)
                for x, y in edges
                if 64 not in cat.catalog()["pairs"][cat.key(x, y)]["source_mib"]
            )
            row = {**dict.fromkeys(cat.names(g), 10), never: 200, a: 80, b: 100}
            r = choose.matches(point, {str(point.cap): row}, 100)
            self.assertEqual(r["fastest"]["final"], b)
            self.assertIn((r["fastest"]["initial"], b), edges)
            self.assertTrue(any(m["initial"] == a for f in r["finals"] for m in f["matches"]))

    def test_receipts_and_independent_failure(self):
        c = CASES["ag-2x8-64"]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            chosen, bad = simulate(root, [c.group], fail=True)
            self.assertTrue(bad)
            ex = nic.Experiment(root, "cap", targets.load(), "strict")
            self.assertEqual(ex.select(c.group, set()), chosen)
            # Both policies read the same screen, but must lock and retime independently.
            other = nic.Experiment(root, "cap", targets.load(), "fastest")
            winners = other.select(c.group, set(), create=True)
            self.assertEqual(ex.root(c), other.root(c))
            self.assertNotEqual(ex.point(c), other.point(c))
            self.assertFalse((other.point(c) / "result.json").exists())
            for name, winner in winners.items():
                screen = read(other.root(CASES[name]) / "matches.json")["fastest"]
                self.assertEqual(winner["policy"], "fastest")
                for k in ("pair_id", "initial", "final", "buf", "x", "y"):
                    self.assertEqual(winner[k], screen[k])
            self.assertIn(
                "ag-2x8-64:ratio",
                read(ex.results / "修复" / c.group / "assessment.json")["failures"],
            )
            timed = ex.point(c) / "selected/initial.xml"
            timed.write_bytes(timed.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "timed XML"):
                ex.select(c.group, set())
            self.assertEqual(other.select(c.group, set()), winners)


def simulate(root, groups, fail=False):
    """Drive the parser and protocol with temporary nccl-tests-shaped CPU fixtures."""
    ref = targets.load()
    ex = nic.Experiment(root, "cap", ref, "strict")
    count = 0

    def launch(out, c, folder, side, b, mode):
        nonlocal count
        count += 1
        a, z = small_pair(c.group)
        level = float(ref[c.name])
        bw = (
            level if side in (z, "final") else level / 1.25 if side in (a, "initial") else level / 3
        )
        if fail and c.name == "ag-2x8-64" and mode == "report" and side == "initial":
            bw = level
        text = fixture(c, mode, bw)
        out.mkdir(parents=True)
        token = uuid.uuid4().hex
        log = out / (token + ".txt")
        log.write_text(text)
        write(
            out / "result.json",
            dict(
                token=token,
                sha=sha(log),
                binding=dict(
                    case=c.name, mode=mode, xml=sha(folder / (side + ".xml")), side=side, buf=b
                ),
                values=bench.parse(text, c, mode),
                ranks={str(i): 5 if mode == "check" else 0 for i in range(c.ranks)},
            ),
        )

    cat.prepared(ex.raw)
    with patch.object(ex, "run_one", launch):
        used = set()
        for g in groups:
            for c in group_cases(g):
                ex.screen(c)
            chosen = ex.select(g, used, create=True)
            for c in group_cases(g):
                ex.time(c, chosen[c.name])
            assert chosen == ex.select(g, set())
        result = ex.assess(groups, False)
    if len(groups) == 4:
        assert count == 36 * len(cat.catalog()["items"]) + 192
        assert len(plain.lines(ex.results / "修复" / "修复前后algbw.csv")) == 25
        with (ex.results / "修复" / "配对明细.csv").open() as f:
            assert len(list(csv.DictReader(f))) == 24
    return chosen, not result

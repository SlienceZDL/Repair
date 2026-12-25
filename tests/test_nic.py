"""Offline contracts for historical schedules. All speeds in this file are test fixtures."""

import contextlib
import csv
import gzip
import io
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from test_protocol import fixture

from repair import bench, nic, plain, rank, targets
from repair import nic_catalog as cat
from repair import nic_select as choose
from repair.nicxml import ORIGINAL, Replay
from repair.plan import CASES, M, read, sha, write
from repair.selection import group_cases


class CatalogTests(unittest.TestCase):
    def test_delivery(self):
        doc = cat.catalog()
        self.assertEqual(len(doc["pairs"]), 644)
        self.assertEqual(len(cat.prepared()), 432)
        self.assertEqual(
            [len(cat.names(g)) for g in ("ag-2x8", "ag-4x8", "ar-2x8", "ar-4x8")], [14, 14, 22, 22]
        )
        self.assertNotIn("vericcl-ar-2x8-23", doc["items"])
        self.assertEqual(sum(len(list(nic.screening(c, "full"))) for c in CASES.values()), 7776)
        self.assertEqual(sum(len(list(nic.screening(c, "cap"))) for c in CASES.values()), 2592)
        self.assertEqual(len(list(nic.reporting())), 8)
        for c in CASES.values():
            for n in cat.names(c.group):
                raw, shape = cat.xml(n, c, c.cap)
                header = f'minBytes="{c.mib * M}" maxBytes="{c.mib * M + 1}"'.encode()
                self.assertEqual(raw.replace(header, ORIGINAL, 1), cat.original(n))
                self.assertEqual(shape["passes"] * shape["step_bytes"] * shape["chunks"], c.mib * M)
        c = CASES["ag-4x8-4"]
        self.assertEqual(min(cat.xml(n, c, 4)[1]["step_bytes"] for n in cat.names(c.group)), 8192)
        with self.assertRaises(ValueError):
            cat.xml("vericcl-ar-4x8-1", c, 4)

    def test_compare_flows(self):
        for g, ids in [("ag-2x8", [10, 14]), ("ar-2x8", [14, 15])]:
            a, b = [f"vericcl-{g}-{n}" for n in ids]
            pool = {}
            c = CASES[g + "-64"]
            p, q = [cat.profile(Replay(cat.xml(x, c, c.cap)[0], c), pool) for x in [a, b]]
            self.assertEqual(cat.compare(p, p)["score"], 1)
            self.assertEqual(cat.compare(p, q), cat.catalog()["pairs"][cat.key(a, b)])
            self.assertEqual(cat.compare(q, p), cat.compare(p, q))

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
        a, b, *others = cat.names(c.group)
        block = {n: 50 for n in others}
        pts = {"4": {a: 105, b: 50, **block}, "2": {a: 50, b: 85, **block}}
        result = choose.matches(c, pts, 100)
        self.assertEqual(len(result["finals"]), 1)
        self.assertEqual(result["eligible_pairs"], 0)  # can't mix buffers
        pts["4"][b] = 85
        self.assertEqual(choose.matches(c, pts, 100)["eligible_pairs"], 1)

    def test_global_choice(self):
        group = "ag-2x8"
        cases = group_cases(group)
        a, b, c, *rest = cat.names(group)
        b, c = sorted([b, c], key=lambda n: -cat.catalog()["pairs"][cat.key(a, n)]["score"])
        ref = {k.name: 100 + i for i, k in enumerate(cases)}
        pts = {
            k.name: {
                "4": {a: 100 + i, b: 86 if not i else 80 + i, c: 79 + i, **dict.fromkeys(rest, 10)}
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
        pts[cases[2].name]["4"][a] = 50
        r = choose.optimize(group, pts, ref)
        self.assertEqual(r["report"][cases[2].name]["status"], "reference")

    def test_receipts_and_independent_failure(self):
        c = CASES["ag-2x8-64"]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            chosen, bad = simulate(root, [c.group], fail=True)
            self.assertTrue(bad)
            ex = nic.Experiment(root, "cap", targets.load())
            self.assertEqual(ex.select(c.group, set()), chosen)
            self.assertIn(
                "ag-2x8-64:ratio", read(root / "NIC配对" / c.group / "assessment.json")["failures"]
            )
            timed = ex.root(c) / "selected/initial.xml"
            timed.write_bytes(timed.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "timed XML"):
                ex.select(c.group, set())


def simulate(root, groups, fail=False):
    """Drive the parser and protocol with temporary nccl-tests-shaped CPU fixtures."""
    ref = targets.load()
    ex = nic.Experiment(root, "cap", ref)
    count = 0

    def launch(out, c, folder, side, b, mode):
        nonlocal count
        count += 1
        a, z = cat.names(c.group)[:2]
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

    with patch.object(ex, "run_one", launch):
        used = set()
        for g in groups:
            for c in group_cases(g):
                d = ex.raw / c.name
                d.mkdir(parents=True)
                for n in cat.names(g):
                    (d / (n + ".xml")).write_bytes(cat.xml(n, c, c.cap)[0])
                ex.screen(c)
            chosen = ex.select(g, used, create=True)
            for c in group_cases(g):
                ex.time(c, chosen[c.name])
            assert chosen == ex.select(g, set())
        result = ex.assess(groups, False)
    if len(groups) == 4:
        assert count == 2592 + 192
        assert len(plain.lines(root / "NIC配对" / "配对algbw.csv")) == 25
        with (root / "NIC配对" / "配对明细.csv").open() as f:
            assert len(list(csv.DictReader(f))) == 24
    return chosen, not result

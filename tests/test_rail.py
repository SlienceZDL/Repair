"""CPU-only test fixtures. No throughput values here come from GPU measurements."""

import csv
import tempfile
import unittest
import uuid
import zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as et

from test_protocol import fixture
from repair import bench, nic, nic_catalog as cat, rail
from repair.nicxml import check_launch, geometry
from repair.plan import CASES, read, sha, write


class RailTests(unittest.TestCase):
    def test_new_pack_and_replay_coverage(self):
        doc = cat.rail()
        self.assertEqual(len(doc["items"]), 64)
        self.assertEqual(len(doc["pairs"]), 36)
        self.assertEqual(len(cat.rail_rows()), 338)
        self.assertEqual(sum(int(r["adopted"]) for r in cat.rail_rows()), 135)
        self.assertEqual(len({v["sha256"] for v in doc["items"].values()}), len(doc["items"]))
        for name, digest in doc["scripts"].items():
            self.assertEqual(sha(cat.ROOT / "synthesis" / name), digest)
        with (cat.ROOT / "xml/rail-checks.csv").open() as f:
            rows = list(csv.DictReader(f))
        expected = set()
        for name, item in doc["items"].items():
            raw = cat.rail_bytes(name)
            for c in CASES.values():
                if item["group"] != c.group:
                    continue
                self.assertIn(name, [r["name"] for r in rail.lineup(c)])
                for b in (4, 16):
                    s = geometry(raw, c, b)
                    expected.add((name, item["sha256"], c.name, b, s["step_bytes"], s["passes"]))
        have = {
            (
                r["xml"],
                r["sha256"],
                r["case"],
                int(r["buffer_mib"]),
                int(r["step_bytes"]),
                int(r["passes"]),
            )
            for r in rows
            if r["safety"] == "valid"
        }
        self.assertEqual(expected, have)
        self.assertEqual(len(rows), len(expected))
        self.assertEqual(len(rows), 768)

    def test_limits_and_pair_filter(self):
        bad = cat.excluded()
        self.assertEqual(Counter(bad.values()), {128: 6})
        active = cat.catalog()
        self.assertEqual((len(active["items"]), len(active["pairs"])), (178, 284))
        self.assertFalse(set(active["items"]) & set(bad))
        self.assertEqual(set(active["items"]), {n for k in active["pairs"] for n in k.split("|")})
        expected = {
            k
            for src in (cat.historical(), cat.rail())
            for k in src["pairs"]
            if not (set(k.split("|")) & set(bad))
        }
        self.assertEqual(expected, set(active["pairs"]))
        c = CASES["ag-2x8-4"]
        with zipfile.ZipFile(cat.ARCHIVE) as z:
            xml = z.read("ag-2x8/vericcl-ag-2x8-13.xml")
        with self.assertRaisesRegex(ValueError, "128 TB"):
            check_launch(xml, c)
        root = et.fromstring(xml)
        for g in root:
            del g[108:]
        self.assertEqual(check_launch(et.tostring(root), c), 108)
        et.SubElement(root[-1], "tb", id="108")
        with self.assertRaisesRegex(ValueError, "rank 15 has 109"):
            check_launch(et.tostring(root), c)

    def test_one_buffer_and_real_column(self):
        ref = rail.references()
        self.assertEqual(ref["SyCCL"]["ag-2x8-4"], "37.58")
        self.assertEqual(ref["SyCCL"]["ar-4x8-64"], "27.46")
        self.assertEqual(ref["NCCL"]["ar-4x8-64"], "32.79")
        for c in CASES.values():
            for b in ("4", "16", "cap"):
                self.assertEqual(nic.buffers(c, b), [c.cap if b == "cap" else int(b)])
        for profile in ("1", "2", "8", "full"):
            with self.assertRaises(ValueError):
                nic.buffers(CASES["ag-2x8-4"], profile)

    def test_priority_keeps_all_candidates(self):
        matched = rail.matching_queues()
        self.assertEqual(len(matched), 7)
        for c in CASES.values():
            ordered = [r["name"] for r in rail.lineup(c)]
            expected = {n for n, r in cat.rail()["items"].items() if r["group"] == c.group}
            self.assertEqual(set(ordered), expected)
            self.assertEqual(len(ordered), len(expected))
            self.assertTrue(matched & expected <= set(ordered[:3]))

    def test_early_and_exhaustive_selection(self):
        options = [dict(name=n) for n in "abc"]

        def measure(item):
            return dict(a=[99, 99, 120, 99, 100], b=[100] * 5, c=[110] * 5)[item["name"]]

        for first, goal, n, name in [
            (True, 100, 2, "b"),
            (True, 120, 3, "c"),
            (False, 100, 3, "c"),
        ]:
            rows, chosen = rail.choose(options, goal, measure, first)
            self.assertEqual((len(rows), chosen["name"]), (n, name))

    def test_frozen_holdout_and_audit(self):
        c = CASES["ag-2x8-4"]
        calls = Counter()

        def fake(out, case, folder, name, buf, mode):
            self.assertEqual(buf, 16)
            calls[mode] += 1
            token = uuid.uuid4().hex
            text = fixture(case, mode, 35 if mode == "report" else 40)
            out.mkdir(parents=True, exist_ok=True)
            path = out / (token + ".txt")
            path.write_text(text)
            write(
                out / "result.json",
                dict(
                    token=token,
                    sha=sha(path),
                    values=bench.parse(text, case, mode),
                    binding=dict(
                        case=case.name,
                        mode=mode,
                        xml=sha(folder / (name + ".xml")),
                        side=name,
                        buf=buf,
                    ),
                    ranks={str(i): 5 if mode == "check" else 0 for i in range(case.ranks)},
                ),
            )

        with tempfile.TemporaryDirectory() as tmp:
            exp = rail.RailExperiment(Path(tmp), "16", True)
            with patch.object(exp, "run_one", fake):
                row = exp.evaluate(c, True, set())
                self.assertFalse(row["pass_SyCCL"])
                self.assertEqual(row["tested"], 1)
                self.assertEqual(exp.evaluate(c, True, set()), row)
                self.assertEqual(exp.evaluate(c, False, set()), row)
                self.assertEqual(calls, {"check": 2, "race": 5, "report": 3})
                marker = exp.root(c) / "selection.json"
                obj = read(marker)
                obj["goal"] = "1"
                write(marker, obj)
                with self.assertRaisesRegex(ValueError, "frozen"):
                    exp.evaluate(c, False, set())
                marker = exp.root(c) / "selection.json"
                obj["goal"] = "37.58"
                write(marker, obj)
                (exp.root(c) / "screen" / row["name"] / "0" / "result.json").unlink()
                with self.assertRaisesRegex(ValueError, "incomplete frozen"):
                    exp.evaluate(c, True, set())
                self.assertEqual(calls, {"check": 2, "race": 5, "report": 3})

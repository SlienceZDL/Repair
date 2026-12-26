"""CPU fixtures only. Verify the stopping rule, not A100 performance."""

import contextlib
import io
import sys
import tempfile
import unittest
import uuid
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from test_protocol import fixture

from repair import bench, nic, nic_first, nic_select, targets
from repair.nic_catalog import catalog, key
from repair.plan import CASES, read, sha, write
from repair.selection import group_cases


def first_pair(case, buf):
    table = {}
    choices = nic_first.candidates(case, [buf], table, 100)
    _, final = next(choices)
    table[str(buf)][final] = 100
    _, initial = next(choices)
    assert key(initial, final) in catalog()["pairs"]
    return initial, final


class SearchTests(unittest.TestCase):
    def test_local_hits_may_need_a_different_predecessor(self):
        group = "ag-2x8"
        cases = group_cases(group)
        reference = targets.load()
        for profile in ("full", "cap"):
            buffers = nic.buffers(cases[0], profile)
            seen = set()

            def measure(c, b, name):
                self.assertNotIn((c.name, b, name), seen)
                seen.add((c.name, b, name))
                x, y = first_pair(c, b)
                # The first 1 GiB hit exceeds the only 2 GiB hit.
                bw = 141 if c.mib == 1024 and b == c.cap else float(reference[c.name])
                return bw if name == y else bw / 1.25 if name == x else 1

            points = nic_first.search(cases, buffers, reference, measure)
            record = nic_select.optimize(group, points, reference, "first")
            for c in cases[:4]:
                self.assertEqual(sum(case == c.name for case, _, _ in seen), 2)
            if profile == "full":
                self.assertEqual(record["selected"]["ag-2x8-1024"]["buf"], 2)
                self.assertEqual(record["selected"]["ag-2x8-2048"]["buf"], 4)
            else:
                self.assertFalse(record["selected"])
                self.assertEqual(record["report"]["ag-2x8-2048"]["status"], "order")

    def test_no_qualifying_final_does_not_launch_initial_only_xml(self):
        c = CASES["ar-4x8-64"]
        ends = {k.split("|")[1] for k in catalog()["pairs"] if k.startswith("vericcl-ar-4x8-")}
        launches = []

        def measure(case, b, n):
            launches.append((b, n))
            return 1

        pts = nic_first.search([c], [16, 8, 4], targets.load(), measure)
        self.assertCountEqual(launches, [(b, n) for n in ends for b in (16, 8, 4)])
        report = nic_select.matches(c, pts[c.name], 100, partial=True)
        self.assertEqual(report["eligible_pairs"], 0)
        self.assertEqual(report["nearest"]["y"], 1)

    def test_partial_edges_require_both_endpoints_on_one_buffer(self):
        c = CASES["ar-2x8-64"]
        x, y = first_pair(c, 16)
        pts = {"16": {y: 100}, "8": {x: 80}}
        report = nic_select.matches(c, pts, 100, partial=True)
        self.assertIsNone(report["fastest"])
        self.assertEqual(report["eligible_pairs"], 0)
        with self.assertRaisesRegex(ValueError, "incomplete screen"):
            nic_select.matches(c, pts, 100)
        pts["16"][x] = 80
        self.assertEqual(nic_select.matches(c, pts, 100, partial=True)["eligible_pairs"], 1)


class FirstWorkflowTests(unittest.TestCase):
    def test_preview_resume_all_and_tamper(self):
        ref = targets.load()
        point = CASES["ag-2x8-64"]
        group = point.group
        calls = Counter()
        captures = []
        interrupted = False

        def launch(exp, out, c, folder, side, b, mode):
            nonlocal interrupted
            self.assertFalse((out / "result.json").exists())
            if not interrupted and calls["race"] == 2:
                interrupted = True
                raise RuntimeError("interrupted endpoint")
            calls[mode] += 1
            initial, final = first_pair(c, b)
            self.assertIn(side, {initial, final, "initial", "final"})
            value = float(ref[c.name]) / (1.25 if side in (initial, "initial") else 1)
            text = fixture(c, mode, value)
            token = uuid.uuid4().hex
            out.mkdir(parents=True, exist_ok=True)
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

        def capture(exp, c, pair, identity, verify=False):
            self.assertEqual(c, point)
            self.assertEqual(pair["xml"], identity["xml"])
            self.assertEqual(pair["buf"] * 2**20, identity["buffer_bytes"])
            captures.append((verify, identity))

        def run(*args):
            with patch.object(sys, "argv", ["repair.nic", *args]):
                nic.main()

        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(nic, "BASE", Path(tmp)),
            patch.object(nic, "addresses", return_value={}),
            patch.object(nic.site, "controller"),
            patch.object(nic.site, "check_files"),
            patch.object(nic.Experiment, "ready"),
            patch.object(nic.Experiment, "run_one", launch),
            patch.object(nic.Experiment, "heat", capture),
        ):
            root = Path(tmp) / "runs/nic-size01"
            path = root / "cases" / point.name
            write(Path(tmp) / "manifest.json", {})
            with self.assertRaisesRegex(RuntimeError, "interrupted endpoint"):
                run("screen", "--case", point.name, "--early-stop")
            self.assertEqual(calls, {"check": 1, "race": 2})
            self.assertFalse(list((path / "screen").glob("b*/*/complete.json")))
            with self.assertRaisesRegex(ValueError, "check the interrupted job"):
                run("screen", "--case", point.name, "--early-stop")
            # Model the operator's verification and archival in the temporary fixture.
            (Path(tmp) / "in-progress.json").rename(Path(tmp) / "interrupted.json")
            run("screen", "--case", point.name, "--early-stop")
            self.assertEqual(calls, {"check": 2, "race": 10})
            self.assertTrue(read(path / "preview/screen.json")["preview"])
            self.assertFalse((path / "screen.json").exists())
            with self.assertRaisesRegex(ValueError, "frozen evidence"):
                run("prepare", "--policy", "strict")
            run("all", "--group", group, "--policy", "first")
            # Six checks and timings per endpoint, plus 2 checks and 6 holdouts per size.
            self.assertEqual(calls, {"check": 24, "race": 60, "report": 36})
            self.assertEqual(captures[0], (False, captures[1][1]))
            self.assertTrue(captures[1][0])
            record = read(root / "first/groups" / (group + ".json"))
            self.assertEqual(record["screening"]["screen_mpirun"], 72)
            self.assertEqual(record["screening"]["saved_mpirun"], 2376 - 72)
            self.assertTrue(read(root / "first/修复" / group / "export.json")["passed"])
            before = calls.copy()
            run("screen", "--group", group, "--early-stop")
            self.assertEqual(calls, before)
            receipt = next((path / "screen").glob("b*/*/0/result.json"))
            receipt.unlink()
            with self.assertRaisesRegex(ValueError, "missing race receipt"):
                run("screen", "--group", group, "--early-stop")
            self.assertEqual(calls, before)

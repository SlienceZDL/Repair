"""CPU-only tests. No result fixture is included in the published A100 tables."""

import io
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from repair import plan, rank, survey
from repair import survey_data as sd
from repair import survey_report as sr
from repair import survey_run as run
from repair import survey_worker as worker
from repair.plan import CASES, M
from repair.targets import GROUPS


def fixture(case, mode, token, bw=40):
    w, n, c = rank.MODES[mode]
    z = "0" if c else "N/A"
    lines = [
        f"# nThread 1 nGpus 1 minBytes {4 * M} maxBytes {2048 * M} step: 2(factor) warmup iters: {w} iters: {n} agg iters: 1 validation: {c} graph: 0"
    ]
    for m in worker.SWEEP:
        p = worker.Point(case.op, case.ranks, m)
        lines.append(
            f"{m * M} {p.total // 4} float {'none' if case.op == 'ag' else 'sum'} -1 11 600 400 {z} {m * M / 1000 / bw} {bw} 20 {z}"
        )
    lines.append("# Out of bounds values : 0 OK")
    lines.extend(f"SV_OK {token} {i} {50 if c else 0}" for i in range(case.ranks))
    return "\n".join(lines) + "\n"


def samples(*values):
    return [
        dict(status="OK", round=i, **{f"bw{m}": x for m in plan.SIZES})
        for i, x in enumerate([999, *values])
    ]


def config(both=False):
    return {
        "session": "survey-test",
        "buffers": "cap",
        "orders": "both" if both else "once",
        "index": sd.CATSHA,
        "kit": "a" * 40,
    }


class Survey(unittest.TestCase):
    def test_release(self):
        rows = sd.verify()
        self.assertEqual(len(rows), 237)
        self.assertEqual(sum(not sd.excluded(r) for r in rows), 219)
        self.assertEqual(sum(sd.candidate(r) for r in rows), 217)
        self.assertEqual(sum(int(r["seven"]) for r in rows), 7)
        self.assertIn("syccl-ar-2x8-cs2m-icu2-i4.xml", sd.catalog()["S003"]["aliases"])
        self.assertEqual(sd.excluded(sd.catalog()["S008"]), "TB+FP32")
        self.assertFalse(sr.neighbors().get("S029"))
        for i in ("S003", "V178", "S009", "V020"):
            r = sd.catalog()[i]
            sd.validate(r, sd.xml(r))

    def test_placements(self):
        self.assertEqual(len(sd.codes("ag-2x8", True)), 12)
        self.assertEqual(sd.codes("ar-4x8", True), ("0123",))
        c = CASES["ag-2x8-4"]
        with patch.object(plan, "addresses", return_value={h: h for h in plan.HOSTS[4]}):
            self.assertEqual(
                [v["host"] for v in plan.mapping(c, worker.machines("10"))],
                ["gpu1"] * 8 + ["gpu0"] * 8,
            )
            self.assertEqual([v["host"] for v in plan.mapping(c)], ["gpu2"] * 8 + ["gpu3"] * 8)
        for code in ("00", "11", "04", "23a", "1230"):
            with self.assertRaises(ValueError):
                worker.machines(code)

    def test_coverage(self):
        rows = list(sd.catalog().values())

        def queue(allowed="0123", both=False, family="all", data=None, retry=False):
            return list(run.work(rows, GROUPS, both, allowed, family, data or {}, retry))

        self.assertEqual(len(queue()), 759)
        self.assertEqual(len(queue(both=True)), 1407)
        self.assertEqual(len(queue(family="syccl")), 106)
        self.assertEqual(len(queue(family="focus")), 128)
        self.assertEqual(len(queue("013")), 324)
        self.assertEqual({c for _, c, _ in queue("01")}, {"01"})
        q = queue("23")
        self.assertEqual(len(q), 108)
        i = q[0][0]["id"]
        data = {(i, "23"): samples(20, 21, 22, 23, 24)}
        self.assertEqual(len(queue("23", data=data)), 107)
        data[i, "23"] = [{"status": "MPI"}]
        self.assertEqual(len(queue("23", data=data)), 107)
        self.assertEqual(len(queue("23", data=data, retry=True)), 108)

    def test_benchmark(self):
        for g in GROUPS:
            c = CASES[g + "-4"]
            for mode in ("check", "race"):
                args = worker.parameters(c, mode)
                self.assertEqual(args[:4], ["-b", str(4 * M), "-e", str(2048 * M)])
                text = fixture(c, mode, "t")
                parsed = worker.parse(text, c, mode, "t")
                self.assertEqual(len(parsed), 10)
                self.assertEqual(parsed[16]["algbw"], 40)
                for bad in (
                    text.replace("SV_OK t 0", "SV_OK t 1"),
                    text.replace("SV_OK t 0", "SV_OK x 0"),
                    text.replace(" 40 20 ", " 12 20 "),
                    text.replace("step: 2", "step: 4"),
                    text.replace("float", "int"),
                    text.replace("0 OK", "2 FAILED"),
                    text.replace("20 0\n", "20 1\n").replace("20 N/A\n", "20 1\n"),
                    text.replace(f"\n{32 * M} ", "\n# "),
                ):
                    with self.assertRaises(ValueError):
                        worker.parse(bad, c, mode, "t")

    def test_high_scores_and_comparisons(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            root = Path(d)
            data = {("S009", code): samples(18, 20, 23, 25, 28) for code in sd.PAIR_CODES}
            data["S009", "03"] = samples(20, 21, 22, 23, 41)
            data["V020", "23"] = samples(32, 39, 40, 41, 42)
            data["S006", "0123"] = samples(80, 81, 82, 83, 84)
            data["S003", "01"] = samples(17, 17, 18, 18, 19)
            data["S028", "01"] = samples(11, 11, 12, 12, 12)
            data["S010", "12"] = samples(48)
            compact = sr.report(root, config(), data)
            self.assertTrue(all(f.suffix in (".md", ".csv") for f in root.iterdir()))
            a = {r["id"]: r for r in sd.read_csv(root / "aggregate.csv") if r["mib"] == "4"}
            self.assertEqual(
                [
                    a["S009"][k]
                    for k in [
                        "peak",
                        "peak_placements",
                        "qualified",
                        "repeated",
                        "best_median",
                        "covered",
                    ]
                ],
                ["41", "03", "1", "0", "23", "6"],
            )
            self.assertEqual(a["S010"]["status"], "INCOMPLETE")
            self.assertEqual(a["V020"]["repeated"], "1")
            self.assertEqual(a["S006"]["meets"], "1")
            self.assertEqual(a["S006"]["qualified"], "0")
            loss = {
                r["placement"]: r
                for r in sd.read_csv(root / "environment.csv")
                if r["mib"] == "4" and r["group"] == "ag-2x8" and r["family"] == "S"
            }
            self.assertEqual(loss["03"]["matched_xml"], "1")
            self.assertEqual(loss["01"]["median_loss_pct"], "0.00")
            matches = sd.read_csv(root / "matches.csv")
            link = next(
                r
                for r in matches
                if r["placement"] == "BEST"
                and r["query"] == "V178"
                and r["kind"] == "nearest_qualified_S"
                and r["mib"] == "4"
            )
            self.assertEqual((link["S"], link["original_match"]), ("S003", "1"))
            lines = (root / "report.md").read_text().splitlines()
            self.assertTrue(any("**41/23**" in r for r in lines))
            pages = list(survey.pages(config(), compact, "ag-2x8", "all", "all"))
            self.assertEqual(len(survey.validate_pages("\n".join(reversed(pages)))), 222)
            for bad in (
                pages[1:],
                pages + pages[:1],
                [pages[0].replace("01,S009", "23,S009")] + pages[1:],
            ):
                with self.assertRaises(ValueError):
                    survey.validate_pages("\n".join(bad))
            self.assertEqual(
                len(
                    survey.validate_pages(
                        "\n".join(survey.pages(config(), compact, "ag-2x8", "focus", "23"))
                    )
                ),
                11,
            )

    def test_launch_restart(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            cfg = config()
            hosts = worker.machines("01")
            info = {
                h: {
                    "ids": [h],
                    "driver": "d",
                    "ip": h,
                    "boot_id": "0",
                    "cores": 10,
                    "manifest": "x",
                    "bonds": {},
                    "rdma": {},
                }
                for h in hosts
            }
            bindings = run.bind(root, info)
            r = sd.catalog()["S009"]
            token_path = root / "active.csv"
            stack.enter_context(patch.object(run, "ACTIVE", token_path))
            stack.enter_context(
                patch.object(run, "staged", side_effect=lambda t: root / (t + ".xml"))
            )
            stack.enter_context(patch.object(run.site, "ready", return_value=info))
            cp = stack.enter_context(patch.object(run.site, "copy_to"))
            stack.enter_context(patch.object(run.site, "worker", return_value=True))

            def mock(case, code, inv, args):
                self.assertEqual(args[-1], "01")
                self.assertEqual(args[2], "4")
                return SimpleNamespace(stdout=fixture(case, args[1], args[-2]), returncode=0)

            stack.enter_context(patch.object(run, "mpi", side_effect=mock))
            stack.enter_context(redirect_stdout(io.StringIO()))
            for i in range(6):
                run.attempt(root, cfg, r, "01", info, bindings, i)
                self.assertFalse(token_path.exists())
                self.assertEqual(len(run.journal(root, cfg)["S009", "01"]), i + 1)
                self.assertTrue(all(p.suffix == ".csv" for p in root.iterdir()))
            self.assertEqual(cp.call_count, 12)
            with self.assertRaises(ValueError):
                run.journal(root, config(True))
            p = root / run.JOURNAL
            p.write_text(p.read_text().replace("S009", "S010", 1))
            with self.assertRaises(ValueError):
                run.journal(root, cfg)
            with self.assertRaises(ValueError):
                run.bind(root, {"gpu0": dict(info["gpu0"], driver="changed")})

    def test_busy_hosts_do_not_block_other_placements(self):
        """Even if the controller's GPUs are busy, 0+1 must be runnable."""
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            stack.enter_context(patch.object(run, "exclusive"))
            stack.enter_context(patch.object(run, "configuration", return_value=config()))
            stack.enter_context(patch.object(run.time, "sleep"))
            stack.enter_context(
                patch.object(
                    run.site,
                    "worker",
                    side_effect=lambda h, *args: {} if h in ("gpu0", "gpu1") else None,
                )
            )
            stack.enter_context(patch.object(run, "bind", return_value={}))
            ready = stack.enter_context(patch.object(run.site, "ready", return_value={}))
            probe = stack.enter_context(patch.object(run.site, "mpi_test"))
            launch = stack.enter_context(
                patch.object(run, "attempt", return_value={"status": "OK"})
            )
            stack.enter_context(redirect_stdout(io.StringIO()))
            args = SimpleNamespace(
                buffers="cap",
                both=False,
                groups=GROUPS,
                available="0123",
                family="focus",
                retry_failed=False,
                limit=0,
            )
            run.run(root, args)
            ready.assert_called_once_with(2, True, hosts=("gpu0", "gpu1"))
            probe.assert_called_once_with(2, {}, ("gpu0", "gpu1"))
            self.assertEqual(launch.call_count, 18 * 6)
            self.assertEqual({c.args[3] for c in launch.call_args_list}, {"01"})

    def test_different_buffer_config_cannot_resume(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "survey-test"
            stack.enter_context(patch.object(run.site, "check_files", return_value="manifest"))
            stack.enter_context(patch.object(run.site, "read", return_value={"kit": "same"}))
            stack.enter_context(patch.object(run.site, "sha", return_value="ref"))
            cfg = run.configuration(root, "cap", False)
            self.assertEqual(cfg, run.configuration(root, "cap", False))
            for profile, both in (("4", False), ("cap", True), ("16", False)):
                with self.assertRaises(ValueError):
                    run.configuration(root, profile, both)

    def test_failed_launch_preserves_marker_until_recovered(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            marker = root / "active.csv"
            stack.enter_context(patch.object(run, "ACTIVE", marker))
            stack.enter_context(patch.object(run, "exclusive"))
            stack.enter_context(
                patch.object(run, "staged", side_effect=lambda t: root / (t + ".xml"))
            )
            info = {
                h: {
                    "ids": [h],
                    "driver": "d",
                    "ip": h,
                    "boot_id": "b",
                    "cores": 4,
                    "manifest": "x",
                    "bonds": {},
                    "rdma": {},
                }
                for h in worker.machines("23")
            }
            bindings = run.bind(root, info)
            stack.enter_context(patch.object(run.site, "ready", return_value=info))
            stack.enter_context(patch.object(run.site, "copy_to"))
            stack.enter_context(patch.object(run.site, "worker", return_value=True))
            stack.enter_context(
                patch.object(
                    run, "mpi", return_value=SimpleNamespace(returncode=2, stdout="failed")
                )
            )
            stack.enter_context(redirect_stdout(io.StringIO()))
            with self.assertRaises(RuntimeError):
                run.attempt(root, config(), sd.catalog()["S009"], "23", info, bindings, 0)
            self.assertTrue(marker.exists())
            self.assertEqual(run.journal(root, config())["S009", "23"][0]["status"], "MPI_2")
            run.recover(root)
            self.assertFalse(marker.exists())
            self.assertFalse(list(root.glob("*.xml")))

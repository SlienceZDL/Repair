"""Offline fixtures only. No host lookup, SSH, native process or real case data."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from repair import archive, diagnosis, site, space
from repair.plan import write

TASK = "a" * 32
RUN = "s" + "b" * 14
CASE = "runs/smoke/cases/ag-2x8-64/b4-k4/examples/solve/output/" + RUN
PROBE = "models/probes/probe-" + "a" * 24 + "/attempt-" + "c" * 32
SESSION = "models/probe-sessions/round-01-" + "1" * 12


class Space(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name).resolve()
        base_patch = patch.object(space, "BASE", base)
        base_patch.start()
        self.addCleanup(base_patch.stop)
        self.root = base / CASE
        self.root.mkdir(parents=True)
        meta = dict(run_id=RUN, task_id=TASK)
        write(self.root / "run.json", dict(**meta, root=str(self.root), case_id="solve"))
        write(self.root / "run-summary.json", dict(**meta, stop_reason="no_qualified_baseline"))
        (self.root / "events.jsonl").write_text(
            json.dumps(dict(**meta, kind="run_finalized")) + "\n"
        )
        self.safe = dict(
            cleanup_confirmed=True, gpu_released=True, safe_to_continue=True, active_jobs=[]
        )
        write(self.root / "reports/calibration-resource-state.json", self.safe)
        write(self.root / SESSION / "launch-result.json", self.safe)
        self.raw = [
            self.root / s
            for s in (
                PROBE + "/sample-01-001.json",
                PROBE + "/result.json",
                SESSION + "/native/j0001.w7.jsonl",
                SESSION + "/collected/host/native/j0042.w0.jsonl",
                "jobs/probe-000542-batch-collect-" + "3" * 32 + "/stdout.log",
            )
        ]
        for i, p in enumerate(self.raw):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(bytes([i]) * 32000)
        self.keep = [
            self.root / s
            for s in (
                "models/cost-0-components.json",
                "models/cost-0-diff.json",
                "best/accepted.json",
                "jobs/other/stdout.log",
                PROBE + "/probe.xml",
                "checkpoints/latest.json",
                SESSION + "/ranks/0/jobs/native/identity.json",
            )
        ]
        for p in self.keep:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"evidence" * 1000)

    def test_archive_integrity_and_recovery(self):
        with patch.object(archive, "BLOCK", 65536):
            self.assertEqual(space.apply("inspect", CASE, False)["gpu3"]["raw_bytes"], 160000)
            out = space.apply("pack", CASE, False)["gpu3"]
        self.assertEqual(out["packed"], 5)
        self.assertGreater(out["saved_bytes"], 0)
        self.assertEqual(len(list((self.root / archive.STORE).glob("*.zip"))), 3)
        self.assertFalse(any(p.exists() for p in self.raw))
        self.assertTrue(all(p.read_bytes() == b"evidence" * 1000 for p in self.keep))
        self.assertEqual(space.apply("verify", CASE, False)["gpu3"]["previous_members"], 5)
        self.assertEqual(space.apply("pack", CASE, False)["gpu3"]["packed"], 0)
        space.apply("restore", CASE, False)
        for i, p in enumerate(self.raw):
            self.assertEqual(p.read_bytes(), bytes([i]) * 32000)
        self.raw[0].write_bytes(b"changed" * 2000)
        with self.assertRaises(ValueError):
            space.apply("restore", CASE, False)
        self.assertTrue(self.raw[0].read_bytes().startswith(b"changed"))

    def test_integrity_failure_is_safe(self):
        with (
            patch.object(archive, "verify", side_effect=ValueError("checksum")),
            self.assertRaises(ValueError),
        ):
            space.apply("pack", CASE, False)
        self.assertTrue(all(p.exists() for p in self.raw))
        space.apply("pack", CASE, False)
        p = next((self.root / archive.STORE).glob("*.zip"))
        p.write_bytes(p.read_bytes()[:-8])
        with self.assertRaises(ValueError):
            space.apply("restore", CASE, False)
        self.assertFalse(any(p.exists() for p in self.raw))

    def test_pack_interrupted_after_publish(self):
        unlink = Path.unlink

        def interrupt(path, *args, **kwargs):
            if path in self.raw and sum(p.exists() for p in self.raw) == 4:
                raise InterruptedError()
            return unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", interrupt), self.assertRaises(InterruptedError):
            space.apply("pack", CASE, False)
        self.assertEqual(space.apply("verify", CASE, False)["gpu3"]["previous_members"], 5)
        self.assertEqual(space.apply("pack", CASE, False)["gpu3"]["packed"], 4)
        space.apply("restore", CASE, False)
        for i, p in enumerate(self.raw):
            self.assertEqual(p.read_bytes(), bytes([i]) * 32000)

    def test_refresh_previous_kit_in_sandbox(self):
        controller = space.BASE / "test-controller"
        worker = space.BASE / "test-worker"
        for directory in (worker, controller):
            code = directory / "Repair/repair/code.py"
            code.parent.mkdir(parents=True)
            code.write_text(directory.name)
        (worker / "env/bin").mkdir(parents=True)
        (worker / "env/bin/python").symlink_to(sys.executable)
        saved = worker / "runs/smoke/records"
        saved.parent.mkdir(parents=True)
        saved.write_text("preserve")
        entries = ["Repair/repair/code.py", "Repair/transport/ssh", "Repair/transport/scp"]
        (controller / "Repair/transport").mkdir()
        for f in entries[1:]:
            (controller / f).write_text("wrapper")
        base = {"vericcl": site.PIN, "files": {"binary": "same"}}
        prior = {"vericcl": site.PREVIOUS_CORE, "files": {"binary": "same"}}
        for name in site.CORE_UPGRADE:
            entries.append(name)
            for root in (controller, worker):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if root == worker and name.endswith("/subtopology.py"):
                    continue
                path.write_text(root.name)
                (prior if root == worker else base)["files"][name] = site.sha(path)
        write(worker / "manifest.json", dict(prior, kit="old"))
        write(controller / "manifest.json", dict(base, kit="new"))

        def remote(host, argv):
            self.assertEqual(host, "gpu2")
            self.assertEqual(argv[:2], ["bash", "-c"])
            self.assertEqual(argv[2].count("cd /root/repair-a100"), 1)
            if len(argv) == 3:
                subprocess.run(["bash", "-n", "-c", argv[2]], check=True)
                return ""
            # Exercise the real swap in an empty temporary worker, without SSH.
            cmd = argv[2].replace("cd /root/repair-a100", "cd .")
            self.assertNotIn("/root/", cmd)
            return subprocess.check_output(["bash", "-c", cmd, *argv[3:]], text=True, cwd=worker)

        def copy(host, src, dst):
            self.assertEqual(dst.name, "kit-update.tar")
            shutil.copyfile(src, worker / dst.name)

        with (
            patch.object(site, "BASE", controller),
            patch.object(site, "PREVIOUS_CORE", prior["vericcl"]),
            patch.object(site, "controller"),
            patch.object(site, "destination"),
            patch.object(site, "check_files"),
            patch.object(site, "fingerprint", return_value=entries),
            patch.object(site, "worker", side_effect=lambda *_: site.sha(worker / "manifest.json")),
            patch.object(site, "copy_to", copy),
            patch.object(site, "remote", remote),
        ):
            (controller / "in-progress.json").write_text("{}")
            with self.assertRaises(ValueError):
                site.refresh("gpu2")
            (controller / "in-progress.json").unlink()
            site.refresh("gpu2")
            site.refresh("gpu2")
            for name in site.CORE_UPGRADE:
                self.assertEqual((worker / name).read_text(), controller.name)
                if name in prior["files"]:
                    self.assertEqual(
                        next(worker.glob(f"kit-backup.*/old-core/{name}")).read_text(), worker.name
                    )
            write(controller / "manifest.json", dict(base, files={"binary": "changed"}))
            with self.assertRaises(subprocess.CalledProcessError):
                site.refresh("gpu2")
        self.assertEqual(saved.read_text(), "preserve")
        self.assertEqual(site.read(worker / "manifest.json")["kit"], "new")
        self.assertEqual((worker / entries[0]).read_text(), controller.name)
        self.assertEqual(
            next(worker.glob("kit-backup.*/old/repair/code.py")).read_text(), worker.name
        )

    def test_heat_policy_path(self):
        relative = "runs/nic-size01/{}/events/ag-2x8-64/examples/heat/output/r123456789abcde"
        for policy in ("fastest", "strict", "first"):
            path = relative.format(policy)
            (space.BASE / path).mkdir(parents=True)
            root, case = space.locate(path)
            self.assertEqual(root, space.BASE / path)
            self.assertEqual(case.mib, 64)
        for path in (
            relative.format("other"),
            relative.format("strict").replace("64", "16"),
            relative.format("fastest").replace("nic-", "other-"),
        ):
            (space.BASE / path).mkdir(parents=True)
            with self.assertRaises(ValueError):
                space.locate(path)

    def test_gates(self):
        for path in (
            "../" + CASE,
            CASE + "/..",
            CASE.replace("smoke", ".."),
            CASE.replace("ag-2x8-64", "ag-2x8-4"),
        ):
            with self.assertRaises(ValueError):
                space.locate(path)
        for name in ("reports/calibration-resource-state.json", SESSION + "/launch-result.json"):
            write(self.root / name, dict(self.safe, gpu_released=False))
            with self.assertRaises(ValueError):
                space.apply("pack", CASE, False)
            write(self.root / name, self.safe)
        (self.root / "run-summary.json").unlink()
        with self.assertRaises(FileNotFoundError):
            space.apply("pack", CASE, False)
        self.assertTrue(all(p.exists() for p in self.raw))

    def test_links(self):
        path = self.raw[0]
        path.unlink()
        path.symlink_to(self.keep[0])
        with self.assertRaises(ValueError):
            archive.archive(self.root, TASK, "pack")
        path.unlink()
        os.link(self.keep[0], path)
        with self.assertRaises(ValueError):
            archive.archive(self.root, TASK, "pack")
        self.assertEqual(self.keep[0].read_bytes(), b"evidence" * 1000)

    def test_worker_release_and_task_binding(self):
        folder = self.root / SESSION
        write(
            folder / "launch.json",
            dict(root=str(folder), task_id=TASK, job=dict(rank_map=[dict(host="worker", rank=2)])),
        )
        with self.assertRaises(ValueError):
            space.check_launches(self.root, TASK, "worker")
        write(
            folder / "ranks/2/rank-result.json",
            dict(rank=2, cleanup_complete=True, gpu_released=True),
        )
        space.check_launches(self.root, TASK, "worker")
        with self.assertRaises(ValueError):
            space.check_launches(self.root, "b" * 32, "worker")

    def test_fit_stream(self):
        p = self.root / "records.json"
        write(
            p,
            [
                dict(identity="abc", summary={"a": 0, "b": 1}),
                dict(
                    identity="abc",
                    flow_id="send:0:2:c1",
                    fit_status="poor_fit",
                    diagnostics=[dict(max_relative_error=0.13)],
                ),
                dict(
                    identity="abc",
                    flow_id="send:0:5:c2",
                    fit_status="needs_confirmation",
                    diagnostics=[dict(confirmation_relative_residuals=[0.01, 0.01])],
                ),
            ],
        )
        with patch.object(diagnosis, "M", 11):
            report = diagnosis.stats(diagnosis.rows(p))
        self.assertEqual(report["by_mode_width"]["2-16/poor_fit"], 1)
        self.assertEqual(report["poor_max_error"]["<=15%"], 1)
        self.assertEqual(report["pending_confirmation_segments"]["<3 points"], 1)

    def test_deployment(self):
        self.assertIn("Repair/transport", site.TAR)
        for cmd in ("ssh", "scp"):
            self.assertTrue(os.access(Path(__file__).parents[1] / "transport" / cmd, os.X_OK))
        self.assertEqual(site.HOSTS[2], ("gpu2", "gpu3"))

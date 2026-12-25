"""CPU contract tests against the pinned fitter. No MPI, GPU or saved calibration."""

import importlib.util
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from repair import plan

if importlib.util.find_spec("vericcl") is None:
    raise unittest.SkipTest("set PYTHONPATH to the pinned VeriCCL checkout")

from vericcl.errors import ResourceCleanupError
from vericcl.execution.budget import BudgetExhausted, StandaloneLease
from vericcl.execution.context import RunContext, StorageFailure
from vericcl.input.loader import load_request
from vericcl.topology import load_topology
from vericcl.verification.online.cost_fitting import fit_curve
from vericcl.verification.online.directed import check_binding, directed_jobs
from vericcl.verification.online.probe_jobs import (
    ProbeContext,
    ProbeFlow,
    payload_sizes,
)
from vericcl.verification.online.remote import NativeProbeDriver
from vericcl.workflow_v5 import WorkflowServices, accept_candidate

from repair import calibration, native, refit, site


class LocalWorkflow(calibration.CalibratedWorkflow):
    @contextmanager
    def stage(self, name):
        lease = self.budgets.acquire(name)
        try:
            yield lease
        finally:
            lease.close(cleanup_confirmed=not self.context.active_jobs)


def native_rows(job, number):
    return [
        dict(
            correct=True,
            gpu_released=True,
            round=number,
            launch=i,
            flow_us={f.flow_id: 2 + job.payload_bytes / 50000 for f in job.flows},
            runtime_identity=dict(fixture=True),
            measured_at="2026-01-01T00:00:00Z",
        )
        for i in range(1, job.launches + 1)
    ]


class Pilot(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        with patch.dict("os.environ", {"REPAIR_ON_SITE": "0"}):
            self.inputs = load_request(
                plan.make_inputs(root / "input", plan.CASES["ag-2x8-64"], 4, 4, True)
            )
        self.ctx = RunContext.create(root, "solve", "s" + "a" * 14)
        self.probes = ProbeContext(
            self.inputs, load_topology(self.inputs), StandaloneLease.after(600), run_context=self.ctx
        )
        self.direct = (ProbeFlow("send", 0, 1),)
        self.concurrent = (ProbeFlow("send", 0, 1), ProbeFlow("send", 0, 2, 1))
        self.driver = native.GuardedProbe()
        self.flow = LocalWorkflow(self.inputs, self.ctx, WorkflowServices(probe_driver=self.driver))
        gate = patch.object(native, "disk_gate")
        gate.start()
        self.addCleanup(gate.stop)
        self.gate = gate

    def test_bounds(self):
        self.assertEqual(calibration.allowance(7200), 0)
        self.assertEqual(calibration.allowance(7500), 300)
        self.assertEqual(calibration.allowance(28800), 3600)
        sketch = self.inputs.request_config["sketch"]
        self.assertEqual(sketch["calibration"]["max_cv"], 0.08)
        self.assertEqual(sketch["calibration"]["max_relative_fit_error"], 0.15)
        self.assertEqual(sketch["trace_and_measure"]["max_cv"], 0.05)
        many = [
            tuple(ProbeFlow("send", a, b, c) for c in range(2))
            for a in range(8)
            for b in range(8)
            if a != b
        ]
        giant = tuple(ProbeFlow("send", 0, d, c) for d in range(1, 8) for c in range(4))
        modes, record = calibration.bounded_modes(
            many + [giant, self.concurrent], set(), 32, self.probes
        )
        self.assertEqual(record["over_width"], 1)
        self.assertEqual(len(modes), 32)
        self.assertIn(self.concurrent, modes)
        self.assertNotIn(giant, modes)
        jobs = list(directed_jobs(self.probes, modes, ensure_base=True))
        self.assertEqual(payload_sizes(self.probes), tuple(1 << i for i in range(17, 22)))
        self.assertEqual(len(jobs), 5 * (144 + 32))
        for m in modes:
            self.assertEqual(
                {j.payload_bytes for j in jobs if j.flows == m}, set(payload_sizes(self.probes))
            )

    def test_whole_vector_filter(self):
        job = next(j for j in directed_jobs(self.probes, [self.concurrent]) if len(j.flows) == 2)
        rows = native_rows(native.replace(job, launches=12), 1)
        rows[0]["flow_us"][job.flows[0].flow_id] *= 2
        rows[6]["flow_us"][job.flows[1].flow_id] /= 3
        kept, log = native.filter_launches(job, rows, 1)
        self.assertEqual(len(kept), 10)
        self.assertEqual(set(log["flagged"]), {1, 7})
        self.assertEqual(log["selected"], [2, 3, 4, 5, 6, 8, 9, 10, 11, 12])
        self.assertEqual(kept[0]["physical_launch"], 2)
        rows[5]["flow_us"][job.flows[0].flow_id] *= 5
        self.assertIsInstance(native.filter_launches(job, rows, 1)[0], str)
        rows[11]["correct"] = False
        with self.assertRaises(ValueError):
            native.filter_launches(job, rows, 1)

    def session(self, jobs, artifacts, context, number, timeout):
        self.iteration += 1
        response = {}
        for job in jobs:
            self.assertEqual(job.launches, 12)
            self.assertIn(job.payload_bytes, payload_sizes(self.probes))
            rows = native_rows(job, number)
            if job.flows in (self.direct, self.concurrent):
                for row in rows:
                    if job.payload_bytes == 524288 and not self.recovering:
                        row["flow_us"][job.flows[0].flow_id] *= 4
                    if self.drift is True and self.recovering and self.iteration % 2 == 0:
                        row["flow_us"][job.flows[0].flow_id] *= 2
                    if (
                        self.drift == "isolated"
                        and self.recovering
                        and len(jobs) == 3
                        and self.iteration % 2 == 0
                        and job is jobs[1]
                    ):
                        row["flow_us"][job.flows[0].flow_id] *= 2
                rows[1]["flow_us"][job.flows[0].flow_id] *= 4
            response[job.job_id] = rows
        return response, dict(
            session=f"models/fixture-{self.iteration}", cleanup_confirmed=True, gpu_released=True
        )

    def calibration(self, drift):
        self.iteration = 0
        self.recovering = False
        self.drift = drift

        def refitting(*args, **kwargs):
            self.recovering = True
            self.iteration += self.iteration % 2
            try:
                return refit.recover(*args, **kwargs)
            finally:
                self.recovering = False

        with (
            patch.object(NativeProbeDriver, "_session", self.session),
            patch.object(calibration, "recover", refitting),
        ):
            self.flow.calibration(
                self.inputs, only_modes=[self.direct, self.concurrent], ensure_base=True
            )
        check_binding(self.flow.model, self.inputs)

    def test_bad_fit_then_clean_independent_refits(self):
        self.calibration(False)
        self.assertEqual([r["accepted"] for r in self.flow.refits], [5, 5])
        for b in payload_sizes(self.probes):
            c = self.flow.model.service_for("link:0:1", b)
            self.assertEqual((c.min_bytes, c.max_bytes, c.source), (b, b, "measured"))
        self.assertEqual(self.flow.model.service_for("link:0:1", 777776).source, "initial")
        self.assertEqual(len([p for p in self.flow.model.profiles if len(p.mode) == 2]), 5)

    def test_bad_independent_refits_rejected(self):
        self.calibration(True)
        self.assertEqual([r["accepted"] for r in self.flow.refits], [0, 0])
        self.assertNotEqual(self.flow.model.service_for("link:0:1", 524288).source, "measured")
        self.assertFalse(any(len(p.mode) == 2 for p in self.flow.model.profiles))

    def test_entire_size_outlier_gets_two_new_executions(self):
        self.calibration("isolated")
        for audit in self.flow.refits:
            self.assertEqual(audit["accepted"], 5)
            for row in plan.read(self.ctx.root / audit["report"])["windows"]:
                spike = row["isolated_spike"]
                self.assertTrue(spike["replaced"])
                self.assertFalse(set(spike["original"]) & set(row["executions"]))
                self.assertEqual(len(set(spike["retry"])), 2)
                self.assertLessEqual(max(row["confirmation_error"], row["drift"]), 0.15)

    def test_moderate_jitter_is_kept_and_missing_sizes_rejected(self):
        job = next(iter(directed_jobs(self.probes, [self.direct])))
        rows = native_rows(native.replace(job, launches=12), 1)
        name = job.flows[0].flow_id
        for row in rows:
            row["flow_us"][name] *= 1.06 if row["launch"] % 2 else 0.94
        selected, audit = native.filter_launches(job, rows, 1)
        self.assertEqual(len(selected), 10)
        self.assertFalse(audit["flagged"])
        timings = [(1000, 12), (2000, 22 * 1.22), (4000, 42)]
        cfg = self.inputs.request_config["sketch"]["calibration"]
        self.assertEqual(fit_curve(timings, 0.10).status, "poor_fit")
        self.assertEqual(fit_curve(timings, cfg["max_relative_fit_error"]).status, "qualified")
        self.assertEqual(
            fit_curve([(1000, 12), (2000, 75), (4000, 42)], cfg["max_relative_fit_error"]).status,
            "poor_fit",
        )
        with self.assertRaisesRegex(ValueError, "incomplete refit"):
            refit.summaries_for([(job, None)] * 3, [(job, None)] * 3, job.payload_bytes)

    def test_optional_stop_does_not_consume_trace_budget(self):
        with patch.object(NativeProbeDriver, "_session", side_effect=BudgetExhausted("slow mode")):
            self.flow.calibration(self.inputs, only_modes=[self.concurrent])
        self.assertTrue(self.flow.extra_stopped)
        with self.flow.stage("online") as lease:
            self.assertGreater(lease.remaining_seconds(), 7200)
        with patch.object(
            calibration, "services_missing", return_value=(set(), [("link:0:1", 524288)])
        ):
            candidate = SimpleNamespace(
                can_execute=True, prediction=SimpleNamespace(exact_completion_ratio=(1, 2))
            )
            evidence = self.flow.measured_evidence(None, candidate, self.inputs)
            self.assertFalse(accept_candidate(None, candidate, evidence).accepted)
        self.assertFalse(
            accept_candidate(
                None, candidate, dict(measured_required=True, trace_complete=False)
            ).accepted
        )

    def test_no_release_blocks_measurement(self):
        with patch.object(
            NativeProbeDriver,
            "_session",
            return_value=({}, dict(session="models/err", cleanup_confirmed=False, gpu_released=False)),
        ):
            with self.assertRaises(ResourceCleanupError):
                self.flow.calibration(self.inputs, only_modes=[self.concurrent])

    def test_low_disk_blocks_launch(self):
        self.gate.stop()
        for node in ("gpu2", "gpu3"):

            def space(host, *_, low=node, **kwargs):
                return dict(ip=host, free=(11 if host == low else 40) * site.GIB)

            with (
                patch.object(site, "worker", space),
                patch.object(native, "addresses", return_value={h: h for h in plan.HOSTS[2]}),
            ):
                with self.assertRaises(StorageFailure):
                    native.disk_gate(self.inputs)

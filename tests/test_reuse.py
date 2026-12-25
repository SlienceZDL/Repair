"""Cross-size and cross-scale contracts. Mathematical timings, no MPI or devices."""

import importlib.util
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from repair import plan

if importlib.util.find_spec("vericcl") is None:
    raise unittest.SkipTest("set PYTHONPATH to the pinned VeriCCL checkout")

from vericcl.execution.budget import StandaloneLease
from vericcl.input.loader import load_request
from vericcl.performance.initial import initial_cost_model
from vericcl.topology import load_topology
from vericcl.verification.online.directed import (
    check_binding,
    directed_jobs,
    run_directed,
)
from vericcl.verification.online.model_publication import model_json
from vericcl.verification.online.probe_jobs import (
    ProbeContext,
    ProbeFlow,
    ProbeResult,
    payload_sizes,
    probe_environment,
)
from vericcl.verification.online.subtopology import seed_subtopology

from repair import refit, reuse


class Fixture:
    driver_kind = "native_msccl"

    def __init__(self):
        self.jobs = []

    def execute(self, job, ctx):
        self.jobs.append(job.job_id)
        coords = {}
        rows = []
        for r in job.rank_map:
            host, device = r["host"], r["device"]
            coords[r["original_rank"]] = 8 * int(host[3:]) + device
            rows.append(
                dict(
                    host=host,
                    device=device,
                    gpu=dict(uuid=f"{host}-{device}"),
                    binary_sha256="fixture",
                    runtime_library=dict(sha256="fixture"),
                    network={"rdma:fixture": dict(guid=host)} if job.host_scope == "inter" else None,
                )
            )
        values = {
            f.flow_id: 1.0 + coords[f.src_rank] + job.payload_bytes * (1 + f.channel) / 50000
            for f in job.flows
        }
        return ProbeResult(
            job.job_id,
            "completed",
            "native_msccl",
            tuple(
                dict(round=1, launch=i + 1, correct=True, gpu_released=True, flow_us=values)
                for i in range(job.launches)
            ),
            cleanup_confirmed=True,
            gpu_released=True,
            provenance=dict(
                measurement_id=job.execution_id,
                measured_at=datetime.now(timezone.utc).isoformat(),
                selected_round=1,
                runtime_identity=dict(
                    task_scope=None,
                    ranks=rows,
                    protocol="Simple",
                    environment=probe_environment(ctx.inputs),
                ),
            ),
        )


def context(root, c):
    inputs = load_request(plan.make_inputs(root / "input", c, c.cap, 4, True))
    return ProbeContext(inputs, load_topology(inputs), StandaloneLease.after(600))


def receipt(folder, case, model):
    sides = {}
    for side in ("initial", "final"):
        xml, aux = folder / (side + ".xml"), folder / (side + ".sidecar.json")
        xml.write_text("fixture")
        aux.write_text("{}")
        sides[side] = dict(xml=plan.sha(xml), sidecar=plan.sha(aux))
    plan.write(folder / "model.json", model_json(model))
    plan.write(
        folder / "pair.json",
        dict(
            revision=plan.PIN,
            case=case.name,
            buf=case.cap,
            tiles=4,
            strategy="portfolio",
            width=0,
            pilot=True,
            sides=sides,
            model=model.version,
            model_sha=plan.sha(folder / "model.json"),
        ),
    )


class Reuse(unittest.TestCase):
    def test_grid_is_identical_across_sizes_widths_tiles_and_node_counts(self):
        observed = {}
        for c in plan.CASES.values():
            for t in c.trials("extended"):
                cfg = plan.documents(c, *t.args("extended"))["sketch"]["calibration"]
                grid = cfg["payload_sizes"]
                self.assertEqual(observed.setdefault((c.op, t.buf), grid), grid)
                self.assertEqual(max(grid), t.buf * plan.M // 2)
                self.assertIn(min(2 * plan.M, t.buf * plan.M // 2), grid)
        self.assertEqual(observed["ag", 4], [1 << i for i in range(17, 22)])
        self.assertEqual(observed["ar", 16], [1 << i for i in range(17, 24)])

    @patch.dict(os.environ, {"REPAIR_ON_SITE": "0"})
    def test_same_session_cross_size_and_induced_resources(self):
        for op, count in (("ag", 144), ("ar", 288)):
            with self.subTest(op=op), tempfile.TemporaryDirectory() as tmp:
                session = Path(tmp)
                sites = {h: dict(ip=h, ids=[h], manifest="test") for h in plan.HOSTS[4]}
                for n in (2, 4):
                    plan.write(session / f"site-{n}.json", {h: sites[h] for h in plan.HOSTS[n]})
                plan.write(
                    session / "config.json",
                    dict(
                        manifest="test",
                        profile="pilot",
                        hosts=plan.addresses(),
                        revision=plan.PIN,
                    ),
                )
                a, b = plan.Case(op, 4, 16), plan.Case(op, 2, 64)
                old, new = [session / "cases" / c.name / f"b{c.cap}-k4" for c in (a, b)]
                ca, cb = context(old, a), context(new, b)
                self.assertEqual(payload_sizes(ca), payload_sizes(cb))
                kind = "send" if op == "ag" else "rrc"
                mode = (ProbeFlow(kind, 16, 24, 3), ProbeFlow(kind, 17, 25, 2))
                triple = (*mode, ProbeFlow(kind, 16, 0, 0))
                jobs = directed_jobs(ca, [mode, triple], ensure_base=True)
                fit = run_directed(ca, initial_cost_model(ca.inputs), jobs=jobs, driver=Fixture())
                self.assertFalse(fit.issues)
                receipt(old, a, fit.model)
                driver = Fixture()
                m = seed_subtopology(cb, reuse.sources(new, b, b.cap), driver)
                self.assertIsNotNone(m)
                check_binding(m, cb.inputs)
                audit = m.metadata["subtopology_v1"]
                self.assertEqual(audit["ranks"], {str(i + 16): i for i in range(16)})
                self.assertEqual(audit["services"], count)
                self.assertEqual(audit["concurrent_modes"], 1)
                self.assertEqual(audit["shared_resources"]["nv16-tx"], "nv0-tx")
                self.assertEqual(audit["shared_resources"]["h2b1-tx"], "h0b1-tx")
                self.assertEqual(audit["shared_resources"]["h3b1-rx"], "h1b1-rx")
                self.assertEqual(len(driver.jobs), 24 if op == "ag" else 30)
                self.assertEqual(m.metadata["resource_max_measured_flows"]["h0b1-tx"], 2)
                self.assertEqual(fit.model.metadata["resource_max_measured_flows"]["h2b1-tx"], 3)
                self.assertEqual(set(m.resources), set(initial_cost_model(cb.inputs).resources))
                self.assertAlmostEqual(m.service_for("link:0:8", 2097152).alpha_us, 17)
                self.assertAlmostEqual(m.service_for("link:8:0", 2097152).alpha_us, 25)
                vectors = [p for p in m.profiles if len(p.mode) == 2]
                self.assertEqual(len(vectors), 1)
                p = vectors[0]
                self.assertAlmostEqual(p.rates[f"{kind}:0:8:c3"], 12500)
                self.assertAlmostEqual(p.rates[f"{kind}:1:9:c2"], 50000 / 3)
                self.assertEqual(
                    set(p.flow_resources[f"{kind}:1:9:c2"]), {"link:1:9", "h0b1-tx", "h1b1-rx"}
                )
                target = (ProbeFlow(kind, 0, 8, 3), ProbeFlow(kind, 1, 9, 2))
                self.assertEqual(list(directed_jobs(cb, [target], existing=m, ensure_base=True)), [])
                self.assertFalse(any(refit.missing(j, m) for j in directed_jobs(cb, [target])))
                self.assertFalse(list(reuse.sources(new, b, b.cap // 2)))
                receipt(new, b, m)
                c = plan.Case(op, 2, 2048)
                future = session / "cases" / c.name / f"b{c.cap}-k4"
                chained = seed_subtopology(
                    context(future, c), reuse.sources(future, c, c.cap), Fixture()
                )
                self.assertEqual(chained.metadata["subtopology_v1"]["parent"], m.version)
                self.assertEqual(
                    chained.service_for("link:0:8", 2097152).measured_at,
                    fit.model.service_for("link:16:24", 2097152).measured_at,
                )
                (old / "model.json").write_text("{}")
                self.assertFalse(list(reuse.sources(new, b, b.cap)))

"""An observer at the actual transition into VeriCCL performance tuning."""

import math
import os
import shutil
import uuid
import xml.etree.ElementTree as ET

from vericcl.execution.budget import StandaloneLease
from vericcl.execution.context import RunContext, finalize_run
from vericcl.input.loader import load_request
from vericcl.performance.serialization import load_model
from vericcl.planner.parameters import bind_artifact_partition
from vericcl.topology import load_topology
from vericcl.verification.online.directed import check_binding
from vericcl.verification.online.trace_causality import validate_trace_causality
from vericcl.xml.lower import LoweringContext
from vericcl.xml.parser import check_xml_bundle

from .calibration import CalibratedWorkflow, services_missing
from .plan import (
    FILES,
    HOSTS,
    OPS,
    PIN,
    STEP_FLOOR,
    M,
    addresses,
    documents,
    make_inputs,
    read,
    require,
    sha,
    write,
)
from .space import after_run


def check_xml(path, case, buf):
    a = ET.parse(path).getroot()
    n = int(a.get("nchunksperloop"))
    d = case.mib * M
    require(
        n > 0
        and d % (4 * n) == 0
        and a.get("proto") == "Simple"
        and a.get("coll") == OPS[case.op]
        and int(a.get("ngpus")) == case.ranks
        and a.get("inplace") == "1"
        and int(a.get("minBytes")) <= d < int(a.get("maxBytes")),
        f"XML workload mismatch: {path}",
    )
    width = int(a.get("nchannels"))
    require(
        (width in (2, 4, 8) or (width == 1 and case.mib <= 16))
        and all(0 <= int(t.get("chan")) < width for t in a.iter("tb")),
        "invalid channel count",
    )
    require(
        all(int(x.get("cnt", 1)) == 1 for x in a.iter("step") if x.get("type") != "nop"),
        "requires count-one Simple transfers",
    )
    piece = d // n
    step = min(piece, buf * M // 2)
    require(step >= STEP_FLOOR and piece % step == 0, "XML outside calibrated step domain")
    return dict(
        channels=width,
        chunks=n,
        chunk_bytes=piece,
        step_bytes=step,
        passes=math.ceil(piece / step),
        tail_bytes=piece % step or step,
    )


class Observation(CalibratedWorkflow):
    def _eligible_channels(self, bundle):
        if not super()._eligible_channels(bundle) or bundle.program is None:
            return False
        d = self.original.size_accounting["nccl_tests_size_bytes"]
        # Apply the same XML policy before selecting an incumbent and at readback.
        return bundle.program.channels in (2, 4, 8) or (bundle.program.channels == 1 and d <= 16 * M)

    # Preserve the admission point and capture its trace before performance tuning.
    def tuning(self):
        require(self.best and self.best.can_execute and self.best_trace, "missing initial admission")
        self.before = (self.best_record, self.best_trace)
        self.context.write_json(
            "reports/before-tuning.json",
            dict(candidate=self.best_record, trace_causality=self.best_trace),
        )
        return super().tuning()


def inputs_at(folder):
    return load_request({k: folder / "input" / (k + ".json") for k in FILES})


def restore(folder, side, case, buf):
    """Check an unedited emitted XML and its original sidecar under the frozen model."""
    orig = inputs_at(folder)
    model = load_model(folder / "model.json")
    check_binding(model, orig)
    sidecar = read(folder / (side + ".sidecar.json"))
    bound = bind_artifact_partition(orig, sidecar)
    path = folder / (side + ".xml")
    shape = check_xml(path, case, buf)
    lease = StandaloneLease.after(3600)
    bundle = check_xml_bundle(
        path.read_text(), sidecar, LoweringContext(bound, load_topology(bound), model, lease)
    )
    require(
        bundle.can_execute
        and bundle.xml_sha256 == sha(path)
        and bound.hyperparameters.slice_size_bytes == shape["chunk_bytes"]
        and bundle.prediction.model_version == model.version
        and bundle.prediction.t_pred_us > 0,
        f"readback failed {side}: {bundle.checks}",
    )
    return bound, bundle, model


def validate_measurement(bundle, model, case):
    require(
        "per_link_binding" in model.metadata
        and set(model.metadata.get("rdma_hosts", {})) == {addresses()[h] for h in HOSTS[case.nodes]}
        and all(model.metadata["rdma_hosts"].values()),
        "incomplete RDMA inventory",
    )
    used, missing = services_missing(bundle, model)
    require(not missing, f"missing measured service at actual payloads: {missing[:10]}")
    return dict(
        services=len(used),
        coverage=bundle.prediction.model_coverage,
        unmeasured_modes=len(bundle.prediction.unmeasured_modes),
        model_us=bundle.prediction.t_pred_us,
    )


def solve(root, case, buf, tiles, pilot, strategy="portfolio", width=0, *, reuse=False):
    """Only a fully sealed pair is eligible for the independent selection stage."""
    root.mkdir(parents=True, exist_ok=True)
    if (root / "pair.json").is_file():
        return pair(root, case, buf, tiles, pilot, strategy, width)
    paths = make_inputs(root / "input", case, buf, tiles, pilot, strategy, width)
    inputs = load_request(paths)
    run_id = "s" + uuid.uuid4().hex[:14]
    ctx = RunContext.create(
        root, "solve", run_id, input_files={n + ".json": p for n, p in paths.items()}
    )
    print("VeriCCL", ctx.root, flush=True)
    flow = Observation(inputs, ctx)
    if reuse:
        from .reuse import sources

        # Lazy discovery. Nominal synthesis must never see an online model.
        flow.services.subtopology_sources = sources(root, case, buf)
    if os.getenv("REPAIR_ON_SITE") == "1":
        from .native import GuardedProbe, GuardedSchedule

        flow.services.probe_driver = GuardedProbe()
        flow.services.native_driver = GuardedSchedule(ctx, inputs)
    result = flow.run()
    done = finalize_run(ctx, result)
    if (
        done.complete
        and (ctx.root / "reports/calibration-resource-state.json").is_file()
        and done.exit_code != 0
        and result.stop_reason != "cleanup_unconfirmed"
    ):
        after_run(ctx)
    require(
        done.complete
        and done.exit_code == 0
        and result.contract_met
        and result.acceptance == "accepted"
        and not ctx.active_jobs,
        f"solve failed: {result.stop_reason}, exit={done.exit_code}. See {ctx.root}/reports and events.jsonl",
    )
    require(
        hasattr(flow, "before")
        and flow.budgets.started_rounds > 0
        and flow.calibration_status == "completed",
        "incomplete calibration or tuning",
    )
    best = read(ctx.root / "best/accepted.json")
    require(
        best["xml_sha256"] == flow.best.xml_sha256 and best["model_version"] == flow.model.version,
        "publication mismatch",
    )
    safety = read(ctx.root / "reports/calibration-resource-state.json")
    require(
        all(safety[k] for k in ("safe_to_continue", "cleanup_confirmed", "gpu_released")),
        "uncertain resource release",
    )
    shutil.copyfile(ctx.root / "models" / (flow.model.version + ".json"), root / "model.json")
    meta = dict(
        revision=PIN,
        case=case.name,
        buf=buf,
        tiles=tiles,
        strategy=strategy,
        width=width,
        pilot=pilot,
        run=str(ctx.root),
        rounds=flow.budgets.started_rounds,
        stop=result.stop_reason,
        model=flow.model.version,
        failures=list(result.optional_failures),
        model_sha=sha(root / "model.json"),
        calibration=[],
        refits=flow.refits,
        sides={},
    )
    reuse_report = ctx.root / "reports/subtopology.json"
    if reuse_report.is_file():
        audit = read(reuse_report)
        meta["reuse"] = {k: v for k, v in audit.items() if k not in ("checks", "skipped")}
        meta["reuse"].update(check_count=len(audit["checks"]), report_sha=sha(reuse_report))
        print(
            "reuse",
            audit["status"],
            audit.get("source"),
            audit.get("services", 0),
            "/",
            audit["required_services"],
            "checks",
            len(audit["checks"]),
            flush=True,
        )
    for f in sorted((ctx.root / "reports").glob("per-link-*.json")):
        detail = read(f)
        meta["calibration"].append(
            dict(
                report=f.name,
                optional=f.name in flow.extra_reports,
                plan=flow.extra_reports.get(f.name),
                requested=len(detail["requested"]),
                measured=len(detail["measured"]),
                missing=len(detail["missing"]),
                modes=detail["requested_modes"],
                qualified=detail["qualified_modes"],
                status=detail["status"],
            )
        )
    require(
        any(not x["optional"] for x in meta["calibration"])
        and all(
            x["status"] == "completed"
            or (x["optional"] and x["status"] == "budget_exhausted" and not x["requested"])
            for x in meta["calibration"]
        ),
        "a measurement pass was incomplete",
    )
    for side, (rec, ref) in (
        ("initial", flow.before),
        ("final", (best["candidate"], best["trace_causality"])),
    ):
        require(
            rec["can_execute"]
            and ref
            and rec["xml_sha256"] == ref["xml_sha256"]
            and sha(ctx.root / ref["path"]) == ref["sha256"],
            "missing trace evidence",
        )
        path = root / (side + ".xml")
        aux = root / (side + ".sidecar.json")
        shutil.copyfile(ctx.root / rec["xml"], path)
        shutil.copyfile(ctx.root / rec["sidecar"], aux)
        require(sha(path) == rec["xml_sha256"], "XML identity changed")
        bound, bundle, model = restore(root, side, case, buf)
        validate_trace_causality(read(ctx.root / ref["path"]), bundle)
        measurement = validate_measurement(bundle, model, case)
        if side == "final":
            require(
                math.isclose(best["t_pred_us"], measurement["model_us"], rel_tol=1e-8),
                "saved and reconstructed predictions differ",
            )
        meta["sides"][side] = dict(
            xml=sha(path),
            sidecar=sha(aux),
            trace=ref,
            record=rec["record"],
            origin=rec["origin"],
            **check_xml(path, case, buf),
            **measurement,
        )
    meta["changed"] = meta["sides"]["initial"]["xml"] != meta["sides"]["final"]["xml"]
    write(root / "pair.json", meta)
    print("sealed", root, "changed", meta["changed"], "diagnostics", len(meta["failures"]), flush=True)
    after_run(ctx)
    return meta


def pair(root, case, buf, tiles, pilot, strategy="portfolio", width=0):
    doc = read(root / "pair.json")
    require(
        (doc["revision"], doc["case"], doc["buf"], doc["tiles"], doc["pilot"])
        == (PIN, case.name, buf, tiles, pilot)
        and (doc["strategy"], doc["width"]) == (strategy, width)
        and doc["model_sha"] == sha(root / "model.json"),
        "stale pair",
    )
    for k, cfg in documents(case, buf, tiles, pilot, strategy, width).items():
        require(read(root / "input" / (k + ".json")) == cfg, f"conflicting {k} input")
    for side, item in doc["sides"].items():
        require(
            item["xml"] == sha(root / (side + ".xml"))
            and item["sidecar"] == sha(root / (side + ".sidecar.json")),
            "pair has changed",
        )
    require(set(doc["sides"]) == {"initial", "final"}, "incomplete pair")
    return doc

"""Schedule the pinned per-link fitter without starving the native tournament."""

from dataclasses import replace
from itertools import islice

from vericcl.errors import ResourceCleanupError
from vericcl.execution.budget import BudgetExhausted
from vericcl.execution.events import emit_event
from vericcl.topology import load_topology
from vericcl.verification.online.campaign import run_calibration
from vericcl.verification.online.directed import (
    _order_modes,
    directed_jobs,
    qualified_component,
)
from vericcl.verification.online.probe_jobs import ProbeContext, payload_sizes
from vericcl.workflow_v5 import PrimaryWorkflow, _channel_cap

from .plan import read, require
from .refit import recover

MAX_FLOWS = 16
RESERVE_S = 7200
EXTRA_S = 3600


def allowance(remaining):
    return max(0, min(EXTRA_S, remaining - RESERVE_S))


def bounded_modes(modes, seen, limit, probes):
    """Select whole vectors. Never project part of a vector onto a different mode."""
    unique = {tuple(sorted(m)) for m in modes if len(m) > 1}
    fresh = unique - seen
    eligible = {m for m in fresh if len(m) <= MAX_FLOWS}
    # Use the pinned resource-aware order even when the solve-wide budget
    # is smaller than the configured per-campaign limit.
    selected = tuple(islice(_order_modes(eligible, probes, limit), limit))
    return selected, dict(
        observed=len(unique),
        repeated=len(unique) - len(fresh),
        over_width=len(fresh) - len(eligible),
        over_limit=len(eligible) - len(selected),
        selected=len(selected),
        max_flows=MAX_FLOWS,
        limit=limit,
        vectors=[[f.flow_id for f in m] for m in selected],
    )


def services_missing(bundle, model):
    from vericcl.performance.rounds import expand

    ops, _ = expand(bundle.executable)
    used = {(op.cost_key, op.payload_bytes) for op in ops.operations if op.kind != "nop"}
    missing = []
    for key, size in sorted(used):
        cost = model.service_for(key, size)
        if not qualified_component(model, "service:" + key, cost):
            missing.append((key, size))
    return used, missing


class CalibratedWorkflow(PrimaryWorkflow):
    """Keep direct measurements mandatory. Budget concurrency separately."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.refits = []
        self.extra_seen = {}
        self.extra_stopped = False
        self.extra_reports = {}
        self.extra_limit = self.original.request_config["sketch"]["calibration"]["mode_limit"]
        # Two full passes, then at most half a pass shared by all repairs.
        self.extra_left = 2 * self.extra_limit
        self.repair_left = self.extra_limit // 2

    def calibration(self, inputs, *, only_modes=None, slice_sizes=(), ensure_base=False):
        require(only_modes is not None, "expected an observed per-link campaign")
        singles = tuple(m for m in only_modes if len(m) == 1)
        if ensure_base or singles:
            reports = self._reports()
            super().calibration(
                inputs, only_modes=singles, slice_sizes=slice_sizes, ensure_base=ensure_base
            )
            path = self._new_report(reports)
            direct = read(path)
            require(
                not direct["requested_modes"] and direct["status"] == "completed",
                f"direct calibration incomplete, inspect {path}",
            )
            if direct["missing"]:
                with self.stage("online") as lease:
                    probes = self._probes(inputs, slice_sizes, lease)
                    if probes is not None:
                        jobs = directed_jobs(
                            probes, singles, existing=self.model, ensure_base=ensure_base
                        )
                        self._recover(probes, list(jobs), path)
        if not any(len(m) > 1 for m in only_modes):
            return
        # The bound covers all comparisons in tuning, not just one call.
        tuning = self.best is not None
        limit = (
            min(self.extra_limit // 4, self.repair_left)
            if tuning
            else min(self.extra_limit, self.extra_left)
        )
        if not limit or self.extra_stopped:
            emit_event(
                self.context,
                "bounded_modes_skipped",
                dict(
                    reason="optional budget",
                    tuning=tuning,
                    observed=sum(len(m) > 1 for m in only_modes),
                ),
            )
            return
        with self.stage("online") as lease:
            probes = self._probes(inputs, slice_sizes, lease)
            if probes is None:
                return
            seconds = probes.lease.remaining_seconds()
            sizes = tuple(payload_sizes(probes))
            seen = self.extra_seen.setdefault(sizes, set())
            selected, record = bounded_modes(only_modes, seen, limit, probes)
            record.update(tuning=tuning, seconds=seconds, payload_bytes=list(sizes))
            emit_event(self.context, "bounded_modes", record)
            print(
                "optional modes",
                record["selected"],
                "/",
                record["observed"],
                "tuning",
                tuning,
                flush=True,
            )
            if not selected:
                return
            seen.update(selected)
            if tuning:
                self.repair_left -= len(selected)
            else:
                self.extra_left -= len(selected)
            reports = self._reports()
            jobs = list(directed_jobs(probes, selected, existing=self.model))
            result = run_calibration(
                probes,
                self.model,
                initial=self.initial_model,
                driver=self.services.probe_driver,
                jobs=jobs,
            )
            path = self._new_report(reports)
            report = read(path)
            safety = read(self.context.root / "reports/calibration-resource-state.json")
            if (
                self.context.active_jobs
                or (self.context.root / "live/native-resource-ownership.json").exists()
                or not all(
                    safety.get(k) is True
                    for k in ("safe_to_continue", "cleanup_confirmed", "gpu_released")
                )
            ):
                raise ResourceCleanupError("uncertain release during concurrency calibration")
            require(
                result.status in ("completed", "budget_exhausted")
                and report["status"] == result.status
                and not report["requested"]
                and not report["missing"],
                "unexpected optional campaign",
            )
            self.model = result.model
            self.extra_reports[path.name] = record
            if result.status == "budget_exhausted":
                self.extra_stopped = True
                self.failures.append("optional mode budget exhausted: " + path.name)
            if result.issues:
                self.failures.append(f"{len(result.issues)} optional calibration issues: {path.name}")
            emit_event(
                self.context,
                "calibration_finished",
                dict(
                    status=result.status,
                    model_version=self.model.version,
                    optional=True,
                    report=path.name,
                    observations=len(result.observations),
                    confirmations=len(result.confirmations),
                    issue_count=len(result.issues),
                ),
            )

            if result.status == "completed" and report["missing_modes"]:
                self._recover(probes, jobs, path, mode_cap=self.extra_limit // 4)

    def _probes(self, inputs, slice_sizes, lease):
        now = lease.manager.clock()
        seconds = allowance(lease.remaining_seconds())
        if seconds < 90:
            emit_event(self.context, "bounded_modes_skipped", dict(reason="trace reserve"))
            return None
        # The parent lease charges actual wall time, including cleanup.
        end = now + seconds
        child = replace(
            lease, work_deadline=end, deadline=end + self.budgets.cleanup_reserve_s, parent=lease
        )
        self._check_deployment(inputs, child)
        bound = _channel_cap(inputs, self.original.solver.max_channels)
        return ProbeContext(
            bound,
            load_topology(bound),
            child,
            run_context=self.context,
            native_driver=self.services.probe_driver,
            slice_sizes=slice_sizes,
        )

    def _recover(self, probes, jobs, path, mode_cap=None):
        before = self.model.version
        try:
            self.model, audit = recover(probes, jobs, self.model, self.initial_model, mode_cap=mode_cap)
        except BudgetExhausted:
            if (
                self.context.active_jobs
                or (self.context.root / "live/native-resource-ownership.json").exists()
            ):
                raise ResourceCleanupError("uncertain release after refit timeout") from None
            audit = dict(stopped=True, accepted=0, reason="refit time limit", windows=[])
        audit.update(
            previous=before, model=self.model.version, source=path.name, optional=mode_cap is not None
        )
        name = f"reports/refit-{len(self.refits) + 1:03d}.json"
        self.context.write_json(name, audit)
        audit.pop("windows")
        audit["report"] = name
        self.refits.append(audit)
        emit_event(self.context, "refit_finished", audit)
        print("refit", audit, flush=True)

    def _reports(self):
        return set((self.context.root / "reports").glob("per-link-*.json"))

    def _new_report(self, before):
        paths = self._reports() - before
        require(len(paths) == 1, "expected a single calibration report")
        return paths.pop()

    def measured_evidence(self, old, new, inputs):
        # A partially calibrated winner must not displace a viable baseline
        # only to fail when the pair is sealed after hours of tuning.
        _, missing = services_missing(new, self.model)
        if missing:
            reason = f"missing measured direct services: {missing[:10]}"
            self.failures.append(reason)
            return dict(
                measured_required=True, trace_complete=False, measured_accepted=False, failure=reason
            )
        return super().measured_evidence(old, new, inputs)

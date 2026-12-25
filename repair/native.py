"""Stop starting native work before any participating volume is exhausted."""

import math
import statistics
import subprocess
from dataclasses import replace

from vericcl.execution.context import StorageFailure
from vericcl.live.native import NativeScheduleDriver
from vericcl.verification.online.remote import NativeProbeDriver

from . import site
from .plan import BASE, HOSTS, addresses


def disk_gate(inputs):
    expected = addresses()
    hosts = HOSTS[inputs.rank_count // 8]

    def check(host):
        # The deployment has already passed the full gate. Recheck identity
        # and space, without invoking MPI or acquiring any GPUs.
        state = site.worker(host, "site", "space", host, timeout=20)
        limit = 32 if host == site.CONTROLLER else 12
        if state["ip"] != expected[host] or state["free"] < limit * site.GIB:
            raise StorageFailure(f"{host}: wrong identity or < {limit} GiB free under {BASE}")

    try:
        site.parallel(check, hosts)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        raise StorageFailure("could not verify participating disks") from exc


SPARES = 2


def filter_launches(job, samples, number):
    """Filter whole simultaneous vectors. Timing is the only trimmable dimension."""
    flows = {f.flow_id for f in job.flows}
    if len(samples) != job.launches + SPARES or not samples:
        raise ValueError("incomplete launch series")
    for i, sample in enumerate(samples, 1):
        if (
            sample["launch"] != i
            or sample["round"] != number
            or sample["correct"] is not True
            or sample["gpu_released"] is not True
            or not sample["runtime_identity"]
            or sample["runtime_identity"] != samples[0]["runtime_identity"]
            or set(sample["flow_us"]) != flows
        ):
            raise ValueError("invalid native sample or changed runtime")
        if any(
            isinstance(y, bool) or not isinstance(y, (float, int)) or not math.isfinite(y) or y <= 0
            for y in sample["flow_us"].values()
        ):
            raise ValueError("invalid native timing")
    flagged = {}
    for flow in sorted(flows):
        values = [s["flow_us"][flow] for s in samples]
        center = statistics.median(values)
        mad = statistics.median(abs(x - center) for x in values)
        threshold = max(0.12 * center, 3.5 * 1.4826 * mad)
        for i, y in enumerate(values, 1):
            if abs(y - center) > threshold:
                flagged.setdefault(i, []).append(flow)
    chosen = [s for s in samples if s["launch"] not in flagged][: job.launches]
    audit = dict(
        flagged=flagged, selected=[s["launch"] for s in chosen], raw=[s["flow_us"] for s in samples]
    )
    if len(chosen) != job.launches:
        return "insufficient complete vectors after outlier filtering", audit
    # The fitter numbers retained samples 1..N. The raw identities (including
    # each rank receipt) and the selection map stay available for audit.
    return [dict(s, physical_launch=s["launch"], launch=i) for i, s in enumerate(chosen, 1)], audit


class GuardedProbe(NativeProbeDriver):
    def execute(self, job, context):
        # Keep the last singleton on the same batch kernel and sampling policy.
        return self.execute_batch([job], context)[job.job_id]

    def _session(self, jobs, artifacts, context, round_index, timeout):
        disk_gate(context.inputs)
        context.lease.check()
        physical = [replace(j, launches=j.launches + SPARES) for j in jobs]
        results, evidence = super()._session(
            physical, artifacts, context, round_index, min(timeout, context.lease.remaining_seconds())
        )
        audit = {}
        for job in jobs:
            data = results.get(job.job_id)
            if not isinstance(data, list):
                continue
            results[job.job_id], audit[job.job_id] = filter_launches(job, data, round_index)
        context.run_context.write_json(
            evidence["session"] + "/sample-filter.json",
            dict(round=round_index, spares=SPARES, jobs=audit),
        )
        return results, evidence


class GuardedSchedule(NativeScheduleDriver):
    def _launch(self, bundle, inputs, **kwargs):
        disk_gate(inputs)
        return super()._launch(bundle, inputs, **kwargs)

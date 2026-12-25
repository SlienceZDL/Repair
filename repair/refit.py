"""Independently remeasure unresolved payloads without widening the measured domain."""

from collections import defaultdict
from dataclasses import replace

from vericcl.errors import ResourceCleanupError
from vericcl.execution.budget import BudgetExhausted
from vericcl.input.schema import DATATYPE_BYTES
from vericcl.verification.online.component_fitting import (
    FitPolicy,
    _identity,
    _qualification,
    _service_key,
    fit_components,
)
from vericcl.verification.online.directed import (
    _record_hardware,
    binding,
    check_binding,
    measured_envelopes,
    qualified_component,
    qualified_profile,
    sealed_version,
)
from vericcl.verification.online.model_publication import (
    ComponentUpdates,
    model_json,
    persist_model,
    publish_model,
)
from vericcl.verification.online.probe_jobs import _mode, execute_jobs, probe_buffsize
from vericcl.xml.capacity import simple_payload_capacity

from .plan import STEP_FLOOR, require


def window(size, cap, unit):
    # Keep both independent fits on the same physical doubling grid.
    grid = tuple(1 << i for i in range(STEP_FLOOR.bit_length() - 1, cap.bit_length()))
    require(
        len(grid) >= 3 and size in grid and all(p % unit == 0 for p in grid), "invalid refit anchor"
    )
    start = max(0, min(grid.index(size) - 1, len(grid) - 3))
    return grid[start : start + 3]


def missing(job, model):
    size = job.payload_bytes
    if len(job.flows) == 1:
        cost = model.service_for(_service_key(job.flows[0]), size)
        return not qualified_component(model, "service:" + _service_key(job.flows[0]), cost)
    vector = tuple(sorted(f.flow_id for f in job.flows))
    return not any(
        p.mode == vector
        and qualified_profile(model, p)
        and p.min_bytes <= size
        and (p.max_bytes is None or size <= p.max_bytes)
        for p in model.profiles
    )


def summaries_for(primary, repeat, anchor):
    all_pairs = primary + repeat
    sizes = {j.payload_bytes for j, _ in primary}
    if len(primary) != 3 or len(repeat) != 3 or len(sizes) != 3 or anchor not in sizes:
        raise ValueError("incomplete refit")
    summaries = [_qualification(job, r) for job, r in all_pairs]
    if len({_identity(job, r) for job, r in all_pairs}) != 1:
        raise ValueError("measurement identity changed")
    if len({r.provenance["measurement_id"] for _, r in all_pairs}) != 6:
        raise ValueError("reused measurement ID")
    if [j.job_id for j, _ in primary] != [j.job_id for j, _ in repeat]:
        raise ValueError("mismatched independent probes")
    return summaries


def confirmed(primary, repeat, anchor, policy):
    """Use the pinned fit, then challenge the entire vector on a fresh session."""
    summaries = summaries_for(primary, repeat, anchor)
    fitted = fit_components(primary, policy, confirmations=repeat)
    replica = fit_components(repeat, policy)
    if fitted.issues or replica.issues:
        raise ValueError("unqualified local curve")
    if not fitted.profiles and not fitted.services:
        raise ValueError("incomplete flow vector")
    max_error = drift = 0.0
    for i, (job, _) in enumerate(primary):
        for f in job.flows:
            name = f.flow_id
            if fitted.profiles:
                p = fitted.profiles[0]
                predicted = p.startup_us[name] + job.payload_bytes / p.rates[name]
            else:
                p = fitted.services[_service_key(f)][0]
                predicted = p.alpha_us + p.beta_us_per_byte * job.payload_bytes
            a = summaries[i][name]["median_us"]
            b = summaries[i + 3][name]["median_us"]
            max_error = max(max_error, abs(predicted - b) / b)
            drift = max(drift, abs(a - b) / min(a, b))
    if max(max_error, drift) > policy.max_relative_fit_error:
        raise ValueError(f"confirmation mismatch error={max_error:.5f} drift={drift:.5f}")
    # A confirmed neighborhood is evidence only for its central/requested
    # physical size. Unrelated payloads, channels and sibling links never inherit it.
    return (
        replace(
            fitted,
            services={
                k: (replace(v[0], min_bytes=anchor, max_bytes=anchor),)
                for k, v in fitted.services.items()
            },
            profiles=tuple(replace(p, min_bytes=anchor, max_bytes=anchor) for p in fitted.profiles),
        ),
        max_error,
        drift,
    )


def measure(probes, jobs, hosts):
    pairs = execute_jobs(jobs, probes, probes.native_driver)
    if probes.run_context.active_jobs or not all(
        r.cleanup_confirmed and r.gpu_released for _, r in pairs
    ):
        raise ResourceCleanupError("refit cleanup or GPU release unconfirmed")
    for _, result in pairs:
        _record_hardware(hosts, result)
    return pairs


def isolated_spikes(primary, repeat, anchor, policy):
    """Discard both observations of a single suspect size, never the slower side alone."""
    for offset in range(0, len(primary), 3):
        a, b = primary[offset : offset + 3], repeat[offset : offset + 3]
        try:
            stats = summaries_for(a, b, anchor)
        except (ValueError, TypeError, KeyError):
            # A non-timing failure is never trimmed. confirmed() logs the rejection.
            continue
        drift = []
        for left, right in zip(stats[:3], stats[3:], strict=True):
            drift.append(
                max(
                    max(x, y) / min(x, y) - 1
                    for x, y in ((v["median_us"], right[k]["median_us"]) for k, v in left.items())
                )
            )
        weak = [i for i, value in enumerate(drift) if value > policy.max_relative_fit_error]
        if len(weak) == 1 and drift[weak[0]] > 2 * policy.max_relative_fit_error:
            yield offset + weak[0], drift[weak[0]]


def retry_spikes(probes, hosts, primary, repeat, anchor, policy):
    repair = dict(isolated_spikes(primary, repeat, anchor, policy))
    if not repair or probes.lease.remaining_seconds() < 90:
        return {}
    # New execution IDs, identical job parameters, two untouched sessions.
    jobs = [replace(primary[i][0], execution_id=None) for i in repair]
    fresh = measure(probes, jobs, hosts)
    if probes.lease.remaining_seconds() < 45:
        return {}
    confirm = measure(probes, jobs, hosts)
    records = {}
    for i, new, check in zip(repair, fresh, confirm, strict=True):
        old = [primary[i], repeat[i]]
        samples = [*old, new, check]
        record = dict(
            payload=old[0][0].payload_bytes,
            drift=repair[i],
            original=[j.execution_id for j, _ in old],
            retry=[new[0].execution_id, check[0].execution_id],
            replaced=False,
        )
        records[i // 3] = record
        if (
            all(r.status == "completed" for _, r in samples)
            and len({j.execution_id for j, _ in samples}) == 4
            and len({_identity(j, r) for j, r in samples}) == 1
        ):
            primary[i], repeat[i] = new, check
            record["replaced"] = True
    return records


def recover(probes, jobs, model, initial, *, mode_cap=None):
    """Repeat weak services in small, complete groups, keeping a trace reserve."""
    cfg = probes.inputs.request_config["sketch"]["calibration"]
    policy = FitPolicy(cfg["max_relative_fit_error"], lease=probes.lease)
    unit = DATATYPE_BYTES[probes.inputs.collective.datatype]
    cap = simple_payload_capacity(probe_buffsize(probes.inputs), unit)
    hosts = dict(model.metadata.get("rdma_hosts", {}))
    records, signatures, profiles = [], {}, []
    services = defaultdict(list)
    seen, pending = set(), defaultdict(list)
    for job in jobs:
        if missing(job, model):
            if mode_cap is not None and len(seen) >= mode_cap and job.flows not in seen:
                continue
            seen.add(job.flows)
            pending[job.payload_bytes].append(job)
    audit = dict(requested=sum(map(len, pending.values())), accepted=0, stopped=False, windows=[])
    for anchor, batch in sorted(pending.items(), reverse=True):
        sizes = window(anchor, cap, unit)
        for offset in range(0, len(batch), 16):
            if probes.lease.remaining_seconds() < 90:
                audit["stopped"] = True
                break
            chunk = batch[offset : offset + 16]
            ladder = [_mode(probes, j.category, j.flows, s) for j in chunk for s in sizes]
            primary = measure(probes, ladder, hosts)
            probes.lease.check()
            if probes.lease.remaining_seconds() < 45:
                audit["stopped"] = True
                break
            repeat = measure(probes, ladder, hosts)
            retries = retry_spikes(probes, hosts, primary, repeat, anchor, policy)
            for i, job in enumerate(chunk):
                left, right = (pairs[i * 3 : i * 3 + 3] for pairs in (primary, repeat))
                record = dict(
                    vector=[f.flow_id for f in job.flows],
                    anchor=anchor,
                    sizes=list(sizes),
                    executions=[j.execution_id for j, _ in left + right],
                )
                audit["windows"].append(record)
                if i in retries:
                    record["isolated_spike"] = retries[i]
                try:
                    update, error, drift = confirmed(left, right, anchor, policy)
                except BudgetExhausted:
                    raise
                except (KeyError, ValueError, TypeError) as exc:
                    record["rejected"] = str(exc)
                    continue
                known = model.metadata.get("calibration_signatures", {})
                if any(
                    known.get(k, v) != v or signatures.get(k, v) != v
                    for k, v in update.signatures.items()
                ):
                    record["rejected"] = "runtime changed"
                    continue
                signatures.update(update.signatures)
                profiles.extend(update.profiles)
                for k, v in update.services.items():
                    services[k].extend(v)
                records.extend(update.records)
                record.update(confirmation_error=error, drift=drift)
                audit["accepted"] += 1
        if audit["stopped"]:
            break
    if not signatures:
        return model, audit
    updates = ComponentUpdates(
        {k: tuple(v) for k, v in services.items()}, tuple(profiles), signatures, records=tuple(records)
    )
    new = publish_model(model, updates, initial=initial, current_signatures=signatures)
    new = measured_envelopes(new, hosts)
    new = replace(new, metadata=dict(new.metadata, per_link_binding=binding(probes.inputs)))
    new = replace(new, version=sealed_version(new))
    check_binding(new, probes.inputs)
    persist_model(
        probes.run_context, new, model_json(model), previous_version=model.version, records=records
    )
    probes.run_context.write_json(f"models/{new.version}-components.json", records)
    return new, audit

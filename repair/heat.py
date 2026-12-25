"""Single invocation, synchronized clocks, raw per-pass records and exact replay."""

import math
import uuid
from collections import defaultdict

from vericcl.execution.budget import StandaloneLease
from vericcl.execution.context import RunContext, finalize_run
from vericcl.execution.status import RunResult
from vericcl.performance.rounds import expand
from vericcl.performance.simulation import predict
from vericcl.verification.online import trace_format as fmt
from vericcl.verification.online.trace_once import TraceContext, capture_once
from vericcl.xml.trace_sidecar import build_v5_trace_sidecar

from .binding import bind, captures, check_heat
from .grid import grid
from .native import GuardedSchedule as NativeScheduleDriver
from .plan import M, read, require, sha, write
from .solve import restore, validate_measurement
from .space import after_run


def geometry(bundle, inputs):
    piece = inputs.hyperparameters.slice_size_bytes
    step = int(inputs.request_config["runtime"]["environment"]["NCCL_BUFFSIZE"]) // 2
    require(
        piece * bundle.program.chunks_per_loop == inputs.size_accounting["nccl_tests_size_bytes"],
        "geometry differs from workload",
    )
    return [min(step, piece - pos) for pos in range(0, piece, step)]


def moves(bundle):
    store = bundle.storage_plan
    for inst in store.instructions:
        value = store.values[inst.inputs[0]]
        dst = store.values[inst.output].rank
        if value.rank != dst:
            require(
                inst.kind in ("send", "rrc") and value.rank == inst.peer and dst == inst.rank,
                "unsupported primitive or source order",
            )
            yield (
                dict(op=inst.operation_id, src=value.rank, dst=dst, channel=inst.channel),
                value.producer,
            )


def modeled(bundle, inputs, model):
    logical = bundle.executable
    physical, mapping = expand(logical)
    # Do not use the final-pass projection stored in candidate/prediction.json.
    p = predict(physical, model, exact=True)
    require(
        math.isclose(p.t_pred_us, bundle.prediction.t_pred_us, rel_tol=1e-8), "round replay differs"
    )
    segments = defaultdict(list)
    for s in p.segments:
        segments[s.operation_id].append([s.start_us, s.end_us, s.rate_bytes_per_us])
    chunks = geometry(bundle, inputs)
    require((mapping is None) == (len(chunks) == 1), "round expansion absent")
    events = []
    for move, producer in moves(bundle):
        for k, n in enumerate(chunks):
            prefix = f"{k}@" if mapping is not None else ""
            key = prefix + move["op"]
            iv = sorted(segments[key])
            require(iv, f"missing physical segments for {key}")
            ready = p.end_times[prefix + producer] if producer else 0.0
            events.append(
                {
                    **move,
                    "pass": k,
                    "bytes": n,
                    "ready": ready,
                    "start": iv[0][0],
                    "end": iv[-1][1],
                    "segments": iv,
                }
            )
    return dict(end_us=p.t_pred_us, model_version=model.version, events=events)


class RawObserver:
    def __init__(self, native):
        self.native = native

    def capture_once(self, plan):
        self.raw = self.native.capture_once(plan)
        return self.raw


def raw_steps(paths, sidecar, timing, passes):
    """Use the checked sidecar rather than treating the XML index as a runtime ordinal."""
    by_key = defaultdict(list)
    iterations = set()
    for rank, path in paths.items():
        fmt.parse_trace(path, sidecar)  # version, header, flags, peer, kind and channel
        data = path.read_bytes()
        _, _, hsize, rsize, r, count, *_ = fmt.RAW_HEADER_STRUCT.unpack_from(data)
        require(rank == r and count > 0, "wrong trace rank")
        for idx in range(count):
            raw = fmt.RawStepTraceRecord(*fmt.RAW_RECORD_STRUCT.unpack_from(data, hsize + idx * rsize))
            iterations.add(raw.iteration)
            require(
                0 < raw.tb_reach <= raw.dependency_done <= raw.transfer_start <= raw.transfer_end,
                "invalid device timeline",
            )
            by_key[rank, raw.tb_id, raw.step_index].append(raw)
    require(set(by_key) == set(sidecar.entries) and len(iterations) == 1, "step set or invocation")
    result = {}
    max_error = 0.0
    for ident, records in by_key.items():
        meta = sidecar.entries[ident]
        require(len(records) == passes, "unexpected physical pass count")
        last = 0
        for k, raw in enumerate(sorted(records, key=lambda x: x.tb_reach)):
            require(last <= raw.tb_reach, "overlapping passes on same TB")
            last = raw.transfer_end
            stamps = [
                timing.timestamp(raw.rank, t)
                for t in (raw.tb_reach, raw.transfer_start, raw.transfer_end)
            ]
            err = max(s.uncertainty_us for s in stamps)
            max_error = max(max_error, err)
            key = (meta.transfer_id, k, raw.rank)
            require(key not in result, "duplicate endpoint")
            result[key] = (tuple(s.value_us for s in stamps), err, raw.channel)
    return result, max_error


def measured(bundle, inputs, steps):
    chunks = geometry(bundle, inputs)
    t0 = min(v[0][0] for v in steps.values())
    last = max(v[0][2] for v in steps.values())
    require(last > t0, "zero duration capture")
    events, uncertain = [], 0
    for move, producer in moves(bundle):
        u, v, key = move["src"], move["dst"], move["op"]
        for k, n in enumerate(chunks):
            (_, start, send_end), eu, ch = steps[key, k, u]
            (_, _, recv_end), ev, rc = steps[key, k, v]
            require(ch == rc == move["channel"], "pair channel")
            ready = steps[producer, k, u][0][2] if producer else t0
            require(ready <= start + 1e-6, "input not ready at sender")
            end = send_end if u // 8 == v // 8 else recv_end
            if u // 8 != v // 8:
                require(end >= start - eu - ev - 1e-6, "clock or endpoint mismatch")
                uncertain += int(end - start <= eu + ev)
            events.append(
                {
                    **move,
                    "pass": k,
                    "bytes": n,
                    "ready": min(ready, start) - t0,
                    "start": start - t0,
                    "end": max(end, start) - t0,
                    "segments": [],
                    "send_end": send_end - t0,
                    "recv_end": recv_end - t0,
                }
            )
    return dict(end_us=last - t0, uncertain_inter=uncertain, events=events)


def capture(root, bundle, inputs, repeat):
    ctx = RunContext.create(root, "heat", "r" + uuid.uuid4().hex[:14])
    native = NativeScheduleDriver(ctx, inputs)
    lease = StandaloneLease.after(1800, cleanup_reserve_s=15)
    observed = RawObserver(native.trace_driver(bundle, inputs, lease))
    sidecar = build_v5_trace_sidecar(bundle)
    ranks = tuple(range(inputs.rank_count))
    caps = {r: (8 * M) // fmt.RAW_RECORD_STRUCT.size for r in ranks}
    run = capture_once(
        sidecar, TraceContext(True, ranks, observed, caps, lease, ctx, warmup_iterations=3)
    )
    require(
        run.global_complete
        and run.evidence_kind == "native_msccl"
        and not ctx.active_jobs
        and set(run.aligned_ranks) == set(ranks),
        f"capture incomplete {ctx.root}: {run.issues[:3]}",
    )
    steps, err = raw_steps(observed.raw.paths, sidecar, run.alignment, len(geometry(bundle, inputs)))
    data = measured(bundle, inputs, steps)
    require(
        run.global_span_us[0] - 1e-6 <= data["end_us"] <= run.global_span_us[1] + 1e-6,
        "span outside clock bounds",
    )
    data.update(
        repeat=repeat,
        span_bounds_us=run.global_span_us,
        max_clock_error_us=err,
        capture=run.capture_id,
        path=str(ctx.root),
        uuid=bundle.xml_sha256,
    )
    require(
        finalize_run(ctx, RunResult(True, "completed", stop_reason="capture")).complete,
        "storage failure",
    )
    after_run(ctx)
    return data


def generate(dest, case, folder, buf, check, identity):
    require(
        case.mib == 64
        and identity["case"] == case.name
        and identity["size_bytes"] == 64 * M
        and identity["trial"] == folder.name
        and identity["buffer_bytes"] == buf * M
        and identity["pair_sha"] == sha(folder / "pair.json")
        and identity["model_sha"] == sha(folder / "model.json"),
        "heatmaps require the exact timed 64 MiB pair",
    )
    path = dest / "events" / case.name
    path.mkdir(exist_ok=True, parents=True)
    bind(path / "binding.json", identity)
    if (path / "audit.json").exists():
        check_heat(dest, case, identity)
        return
    version = read(folder / "pair.json")["model"]
    cases = {}
    series = {}
    for side in ("initial", "final"):
        inputs, bundle, model = restore(folder, side, case, buf)
        require(
            model.version == version == identity["model"]
            and bundle.xml_sha256 == identity["xml"][side]
            and sha(folder / (side + ".sidecar.json")) == identity["sidecar"][side]
            and int(inputs.request_config["runtime"]["environment"]["NCCL_BUFFSIZE"]) == buf * M,
            "wrong model, buffer, XML or sidecar",
        )
        validate_measurement(bundle, model, case)
        cases[side] = (inputs, bundle)
        series["model_" + side] = modeled(bundle, inputs, model)
        write(path / (side + "-model.json"), series["model_" + side])
    collect(dest, case, cases, series, check, identity)


def collect(dest, case, cases, series, check, identity):
    """Capture both fixed schedules under the same verified benchmark identity."""
    path = dest / "events" / case.name
    out = dest / "热图" / f"{case.nodes}x8-{case.op.upper()}.csv"
    version = identity["model"]
    require(case.mib == 64 and identity["case"] == case.name, "wrong paired case")
    bind(path / "binding.json", identity)
    for side in ("initial", "final"):
        inputs, bundle = cases[side]
        require(
            bundle.xml_sha256 == identity["xml"][side]
            and int(inputs.request_config["runtime"]["environment"]["NCCL_BUFFSIZE"])
            == identity["buffer_bytes"],
            "unexpected capture XML or buffer",
        )
    for i in range(5):
        for side in ("initial", "final") if i % 2 == 0 else ("final", "initial"):
            eventfile = path / f"{side}-{i}.json"
            inputs, bundle = cases[side]
            if not eventfile.exists():
                check()
                observation = capture(path, bundle, inputs, i)
                observation["binding_sha"] = sha(path / "binding.json")
                write(eventfile, observation)
            item = read(eventfile)
            require(item["uuid"] == bundle.xml_sha256 and item["repeat"] == i, "stale capture")
    summary = captures(path, identity)
    for side in cases:
        series["measured_" + side] = read(path / f"{side}-{summary[side]['chosen']}.json")
    result = grid(out, case, series)
    bind(
        path / "audit.json",
        dict(**result, model=version, binding=identity, captures=summary, csv_sha=sha(out)),
    )
    check_heat(dest, case, identity)
    print(out, result, flush=True)

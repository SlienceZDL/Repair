"""Use an immutable timed VeriCCL XML with the same physical trace path as Repair."""

import json

from vericcl.execution.budget import StandaloneLease
from vericcl.input.loader import load_request
from vericcl.performance.initial import initial_cost_model
from vericcl.topology import load_topology
from vericcl.xml.v5_lower import evaluate_program
from vericcl.xml.v5_model import LoweringContext
from vericcl.xml.v5_program import emit_native_xml

from . import heat
from .binding import bind as freeze
from .binding import check_heat
from .nic_catalog import digest, xml
from .nicxml import MAX_TBS, Replay, check_launch, geometry
from .plan import M, documents, require, sha
from .selection import SIDES


def bind(path, obj):
    freeze(path, json.loads(json.dumps(obj)))


def decode(folder, case, name, buf):
    require(case.mib == 64, "heatmap size")
    raw, _ = xml(name, case, buf)
    return admit(folder, case, raw, buf)


def reconstruct(folder, case, raw, buf):
    check_launch(raw, case)
    shape = geometry(raw, case, buf)
    # Use the deployment/topology template only. Bind the actual XML's partition.
    cfg = documents(case, min(buf, case.cap), case.tile_counts[0])
    cfg["runtime"]["environment"]["NCCL_BUFFSIZE"] = str(buf * M)
    cfg["runtime"].setdefault("limits", {})["tbs_per_rank"] = MAX_TBS
    sk = cfg["sketch"]
    sk["hyperparameters"]["slice_size_bytes"] = shape["chunk_bytes"]
    sk["solver"].update(max_channels=8, channel_candidates=[1, 2, 4, 8])
    sk["calibration"] = {"enabled": False, "granularity": "per_link"}
    sk["budgets"]["max_tuning_rounds"] = 0
    sk["symbolic"]["loop_iterations"] = max(3, shape["passes"])
    cfg["runtime"]["xml_size_range"] = dict(min_bytes=4 * M, max_bytes=2048 * M + 1)
    paths = {}
    for k, v in cfg.items():
        paths[k] = folder / "input" / (k + ".json")
        bind(paths[k], v)
    inputs = load_request(paths)
    # v5 requires a cost model for program admission. No prediction is consumed by the heatmap.
    model = initial_cost_model(inputs)
    ctx = LoweringContext(inputs, load_topology(inputs), model, StandaloneLease.after(3600))
    storage, program = Replay(raw, case).native()
    require(emit_native_xml(program, inputs).encode() == raw, "XML replay mismatch")
    return ctx, storage, program, shape


def admit(folder, case, raw, buf):
    name = digest(raw)
    ctx, storage, program, shape = reconstruct(folder, case, raw, buf)
    inputs = ctx.inputs
    bundle = evaluate_program(("paired", name), storage, program, raw.decode(), ctx)
    require(
        bundle.can_execute
        and len(bundle.checks) == 8
        and all(x.status.value == "valid" for x in bundle.checks.values())
        and bundle.xml_sha256 == digest(raw)
        and len(heat.geometry(bundle, inputs)) == shape["passes"]
        and (bundle.executable.round_bytes is None) == (shape["passes"] == 1),
        f"VeriCCL XML cannot be replayed: {name} {bundle.checks}",
    )
    return inputs, bundle


def generate(session, case, folder, selected, identity, check):
    path = session / "events" / case.name
    require(
        case.mib == 64
        and identity["case"] == case.name
        and identity["size_bytes"] == 64 * M
        and identity["selection_sha"] == sha(folder / "selection.json")
        and identity["buffer_bytes"] == selected["buf"] * M,
        "wrong timed selection",
    )
    if (path / "audit.json").exists():
        verify(session, case, identity)
        return
    bind(path / "binding.json", identity)
    cases = {}
    for side in SIDES:
        original = folder / (side + ".xml")
        inputs, bundle = decode(path / side, case, selected[side], selected["buf"])
        require(
            bundle.xml_sha256 == identity["xml"][side] == sha(original),
            "trace differs from timing",
        )
        bind(path / side / "sidecar.json", bundle.sidecar)
        cases[side] = inputs, bundle
    bind(path / "metadata.json", metadata(path))
    heat.collect(session, case, cases, check, identity)
    verify(session, case, identity)


def metadata(path):
    return {
        str(f.relative_to(path)): sha(f)
        for f in [
            *(path / side / "sidecar.json" for side in SIDES),
            *(
                path / side / "input" / (k + ".json")
                for side in SIDES
                for k in ("atom", "sketch", "topology", "runtime")
            ),
        ]
    }


def verify(session, case, identity):
    path = session / "events" / case.name
    from .plan import read

    require(read(path / "metadata.json") == metadata(path), "replay metadata changed")
    for side in SIDES:
        require(
            read(path / side / "sidecar.json")["xml_sha256"] == identity["xml"][side],
            "wrong sidecar",
        )
    check_heat(session, case, identity)

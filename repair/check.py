"""CPU-only compatibility check against the pinned VeriCCL checkout."""

import tempfile
from pathlib import Path

from .plan import CASES, STEP_FLOOR, M, make_inputs, require, step_grid


def check_startup(root):
    """Run the exact wrapper and pinned workflow up to the start of synthesis."""
    from unittest.mock import patch

    from .solve import Observation, solve

    class StartupComplete(Exception):
        pass

    def stop_before_synthesis(flow):
        require((flow.context.root / "effective-request.json").is_file(), "missing workflow input")
        require(not flow.context.active_jobs, "unexpected jobs during startup")
        raise StartupComplete

    with patch.object(Observation, "initial_candidates", stop_before_synthesis):
        try:
            solve(root, CASES["ag-2x8-64"], 4, 4, True)
        except StartupComplete:
            print("Workflow initialization OK (stopped before synthesis)")
            return
    raise RuntimeError("missing initial synthesis stage")


def check():
    from vericcl.execution.budget import StandaloneLease
    from vericcl.input.loader import load_request
    from vericcl.planner.parameters import initial_parameter_domain
    from vericcl.topology import load_topology
    from vericcl.verification.online.directed import directed_jobs
    from vericcl.verification.online.probe_jobs import ProbeContext, payload_sizes

    n = 0
    done = set()
    with tempfile.TemporaryDirectory() as tmp:
        check_startup(Path(tmp) / "entry")
        for c in CASES.values():
            for trial in c.trials("extended"):
                b, k = trial.buf, trial.tiles
                paths = make_inputs(Path(tmp) / c.name / trial.name, c, *trial.args("extended"))
                inputs = load_request(paths)
                sk = inputs.request_config["sketch"]
                top = load_topology(inputs)
                domain = initial_parameter_domain(inputs)
                piece = c.total // (k if c.op == "ag" else 8 * k)
                require(
                    inputs.size_accounting["nccl_tests_size_bytes"] == c.mib * M
                    and inputs.hyperparameters.slice_size_bytes == piece,
                    "size accounting changed",
                )
                require(
                    domain.candidates
                    and {x.channels for x in domain.candidates}
                    == set(sk["solver"]["channel_candidates"])
                    and all(x.slice_bytes == piece for x in domain.candidates),
                    f"domain {c.name} {b} {k}",
                )
                ctx = ProbeContext(inputs, top, StandaloneLease.after(60))
                sizes = payload_sizes(ctx)
                cap = b * M // 2
                require(
                    sizes == tuple(step_grid(c.op, b))
                    and sizes[0] == STEP_FLOOR
                    and all(a * 2 == b for a, b in zip(sizes[:-1], sizes[1:], strict=True))
                    and all(
                        min(piece // factor, cap) in sizes
                        for factor in (1, *sk["repair"]["refinement_factors"])
                    )
                    and min(2 * M, cap) in sizes
                    and max(sizes) == cap,
                    "probe granularity",
                )
                if c.group not in done:
                    singles = {j.flows[0] for j in directed_jobs(ctx, set(), ensure_base=True)}
                    require(
                        len(singles) == (len(top.links) + c.ranks) * (1 if c.op == "ag" else 2),
                        "incomplete single-flow campaign",
                    )
                    print(c.group, len(top.links), "directions", len(singles), "service keys")
                    done.add(c.group)
                n += 1
    require(n == 564, "incomplete matrix")
    print(n, "validated configurations (CPU only)")


if __name__ == "__main__":
    check()

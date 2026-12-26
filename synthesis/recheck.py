"""Reconstruct one exact v5 program and revalidate it for a different D and NCCL_BUFFSIZE."""

import argparse
import tempfile
from pathlib import Path

from vericcl.symbolic_full.checks import CHECKS, full_check
from vericcl.xml.v5_lower import (
    _capacity,
    _launch_geometry,
    _validate_bindings,
    _validate_xml_text,
)
from vericcl.xml.v5_program import build_executable, execution_dependencies

from repair.nic_catalog import digest
from repair.nic_heat import admit, reconstruct
from repair.plan import CASES, M, require


def safety(folder, case, raw, buf):
    """Run the runtime checks and all symbolic checks without forecasting a new time."""
    ctx, storage, program, shape = reconstruct(folder, case, raw, buf)
    _validate_xml_text(raw.decode(), program, ctx.inputs)
    execution_dependencies(program, lease=ctx.lease)
    _validate_bindings(program, storage, ctx)
    _launch_geometry(program, storage, ctx)
    require(_capacity(program, ctx).compatible, "runtime capacity")
    executable = build_executable(program, storage, ctx)
    report, _ = full_check(
        raw.decode(),
        storage,
        program,
        executable,
        ctx.inputs,
        ctx.topology,
        backend="cudd",
        lease=ctx.lease,
    )
    require(report.valid and report.checks == dict.fromkeys(CHECKS, "valid"), report.message)
    require(
        any(
            p["bytes"] == case.mib * M
            and p["passes"] == p["loops"] == shape["passes"]
            and not p["deadlock"]
            for p in report.statistics["progress"]
        ),
        "partial progress check",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("case", choices=CASES)
    p.add_argument("buf_mib", type=int)
    p.add_argument("--safety", action="store_true", help="check symbolic and runtime safety only")
    a = p.parse_args()
    raw = a.file.read_bytes()
    with tempfile.TemporaryDirectory() as td:
        if a.safety:
            safety(Path(td), CASES[a.case], raw, a.buf_mib)
        else:
            admit(Path(td), CASES[a.case], raw, a.buf_mib)
    print(digest(raw), a.case, a.buf_mib, "valid")


if __name__ == "__main__":
    main()

"""Render on gpu3 only after rechecking the timed pair and ten on-site traces."""

import tempfile
from pathlib import Path

from . import binding, grid, plot
from .nic_catalog import xml
from .nicxml import Replay
from .plan import CASES, M, read, require, sha, write
from .selection import SIDES


def expected(case, pair, side):
    raw, shape = xml(pair[side], case, pair["buf"])
    require(shape == pair["geometry"][side], "changed physical transfer sizes")
    program = Replay(raw, case)
    return {
        (name, k): (program.incoming[u][0], u[0], program.channel[u], shape["step_bytes"])
        for u, name, _, _ in program.ops
        if u in program.incoming
        for k in range(shape["passes"])
    }


def inspect(session, case, pair, identity):
    folder = session / "events" / case.name
    csv = session / "热图" / f"{case.nodes}x8-{case.op.upper()}.csv"
    meta = read(folder / "audit.json")
    require(
        case.mib == 64
        and identity["case"] == case.name
        and identity["size_bytes"] == 64 * M
        and identity["buffer_bytes"] == pair["buf"] * M
        and identity["xml"] == pair["xml"]
        and sha(csv) == meta["csv_sha"],
        "heatmap not bound to timed 64 MiB pair",
    )
    binding.check_heat(session, case, identity)
    summary = binding.captures(folder, identity)
    require(meta["binding"] == identity, "unexpected audit identity")
    series, receipts = {}, {}
    for side in SIDES:
        saved = meta["captures"][side].copy()
        require(saved == summary[side], "measured trace digest or choice changed")
        transfers = expected(case, pair, side)
        receipts[side] = []
        for i in range(5):
            item = read(folder / f"{side}-{i}.json")
            proof = grid.verify_receipt(folder, case, item)
            require(item["native_receipt"] == proof, "trace receipt changed")
            grid.check_transfers(item, transfers)
            receipts[side].append(proof)
            if i == saved["chosen"]:
                series["measured_" + side] = item
    return csv, series, receipts, summary


def draw(session, case, pair, identity, *, fonts=None):
    csv, series, receipts, summary = inspect(session, case, pair, identity)
    out = csv
    out.parent.mkdir(exist_ok=True)
    # Recompute every cell before rendering, including when resuming a completed capture.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        rebuilt = Path(tmp) / out.name
        detail = grid.grid(rebuilt, case, series)
        digest = sha(rebuilt)
        require(digest == sha(out), "CSV differs from measured transfer events")
    proof = dict(
        **detail,
        binding=identity,
        captures=summary,
        native_receipts=receipts,
        source_audit_sha=sha(session / "events" / case.name / "audit.json"),
        csv_sha=digest,
    )
    binding.bind(out.with_suffix(".audit.json"), proof)
    plot.render(out, fonts)
    pdf = out.with_suffix(".pdf")
    write(
        out.with_suffix(".plot.json"),
        dict(
            csv_sha=digest,
            pdf_sha=sha(pdf),
            audit_sha=sha(out.with_suffix(".audit.json")),
            source=grid.SOURCE,
        ),
    )
    print(
        case.name,
        grid.SOURCE,
        detail["end_us"],
        "peak MiB",
        detail["peak_MiB"],
        "vmax MiB",
        detail["vmax_MiB"],
        flush=True,
    )
    return out


def draw_groups(exp, groups, *, fonts=None, compat17=False):
    used = set()
    for group in groups:
        chosen = exp.select(group, used)
        require(chosen, "no measured pair for " + group)
        case = CASES[group + "-64"]
        pair = chosen[case.name]
        _, identity = exp.measured(case, pair, used)
        csv = draw(exp.results, case, pair, identity, fonts=fonts)
        if compat17:
            print(plot.compatible_csv(csv, exp.results / "热图-兼容17列"))

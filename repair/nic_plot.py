"""Render on gpu3 only after rechecking the timed pair and ten on-site traces."""

import tempfile
from pathlib import Path

from . import binding, grid, plot
from .nic_catalog import xml
from .nicxml import Replay
from .plan import BASE, CASES, PIN, M, read, require, sha, write
from .selection import SIDES

OLD_KIT = "a77c7b1baa7112cd9e994a623bc4c8b0c8f3c463"


def old_manifest(path):
    """The older deployment may only be opened for offline plotting."""
    p = Path(path).resolve()
    require(
        p.parent.parent == BASE
        and p.parent.name.startswith("kit-backup.")
        and p.name == "manifest.json",
        "expected the saved gpu3 manifest",
    )
    record = read(p)
    require(record["kit"] == OLD_KIT and record["vericcl"] == PIN, "unexpected archived deployment")
    return p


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


def inspect(session, case, pair, identity, archived):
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
    if archived:
        identity = dict(identity, model="NICusage-nominal-v5")
        require(meta["model"] == identity["model"], "unexpected archived audit")
    else:
        binding.check_heat(session, case, identity)
    summary = binding.captures(folder, identity, archived=archived)
    require(meta["binding"] == identity, "unexpected audit identity")
    series, receipts = {}, {}
    for side in SIDES:
        saved = meta["captures"][side].copy()
        if archived:
            # Never open the old model events or take even an axis limit from the mixed table.
            saved.pop("model_sha")
        require(saved == summary[side], "archived trace digest or choice changed")
        transfers = expected(case, pair, side)
        receipts[side] = []
        for i in range(5):
            item = read(folder / f"{side}-{i}.json")
            proof = grid.verify_receipt(folder, case, item)
            if archived:
                # Old capture JSON omitted the kind. The native report above must establish it.
                item.setdefault("evidence_kind", grid.SOURCE)
            else:
                require(item["native_receipt"] == proof, "trace receipt changed")
            grid.check_transfers(item, transfers)
            receipts[side].append(proof)
            if i == saved["chosen"]:
                series["measured_" + side] = item
    return csv, series, receipts, summary


def draw(session, case, pair, identity, *, archived=False, fonts=None):
    csv, series, receipts, summary = inspect(session, case, pair, identity, archived)
    out = session / "热图-实测" / csv.name if archived else csv
    out.parent.mkdir(exist_ok=True)
    # Recompute every cell before rendering, including when resuming a completed capture.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        rebuilt = Path(tmp) / out.name
        detail = grid.grid(rebuilt, case, series)
        digest = sha(rebuilt)
        if archived and not out.exists():
            rebuilt.replace(out)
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
    plot.render(out, fonts, matched=True)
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


def draw_groups(exp, groups, *, archived=False, fonts=None, compat17=False):
    used = set()
    for group in groups:
        chosen = exp.select(group, used)
        require(chosen, "no measured pair for " + group)
        case = CASES[group + "-64"]
        pair = chosen[case.name]
        _, identity = exp.measured(case, pair, used)
        csv = draw(exp.folder, case, pair, identity, archived=archived, fonts=fonts)
        if compat17:
            print(plot.compatible_csv(csv, exp.folder / "热图-兼容17列"))

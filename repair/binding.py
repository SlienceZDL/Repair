"""Bind the two sides of a 64 MiB capture to the completed bandwidth experiment."""

from .grid import SOURCE
from .plan import read, require, sha, write
from .selection import SIDES


def bind(path, record):
    if path.exists():
        require(read(path) == record, f"frozen evidence changed at {path}")
    else:
        write(path, record)


def captures(folder, identity, *, archived=False):
    require(read(folder / "binding.json") == identity, "heatmap binding changed")
    summary = {}
    seen = set()
    for side in SIDES:
        paths = [folder / f"{side}-{i}.json" for i in range(5)]
        runs = [read(p) for p in paths]
        digest = identity["xml"][side]
        tokens = {r["capture"] for r in runs}
        require(len(tokens) == 5 and not tokens & seen, "reused capture")
        seen.update(tokens)
        require(
            all(
                r["uuid"] == digest
                and (r.get("evidence_kind") == SOURCE or (archived and "evidence_kind" not in r))
                and r["repeat"] == i
                and r["binding_sha"] == sha(folder / "binding.json")
                and r["end_us"] > 0
                for i, r in enumerate(runs)
            ),
            "trace does not match timed pair",
        )
        chosen = sorted(runs, key=lambda r: r["end_us"])[2]
        summary[side] = dict(
            times_us=[r["end_us"] for r in runs],
            chosen=chosen["repeat"],
            uncertainty_us=chosen["max_clock_error_us"],
            uncertain_inter=chosen["uncertain_inter"],
            xml=digest,
            traces=[sha(p) for p in paths],
        )
    return summary


def check_heat(session, case, identity):
    from .plot import load

    require(
        case.mib == 64 and identity["case"] == case.name, "only the timed 64 MiB pair is eligible"
    )
    path = session / "热图" / f"{case.nodes}x8-{case.op.upper()}.csv"
    event = session / "events" / case.name
    meta = read(event / "audit.json")
    require(
        meta["binding"] == identity
        and meta["source"] == SOURCE
        and sha(path) == meta["csv_sha"]
        and meta["captures"] == captures(event, identity),
        "heatmap mismatch",
    )
    _, _, _, constants, _ = load(path)
    for i, side in enumerate(SIDES):
        sample = meta["captures"][side]
        end = sample["times_us"][sample["chosen"]]
        require(
            meta["end_us"]["measured_" + side] == end and constants[i] == end / 1000,
            "wrong measured end",
        )

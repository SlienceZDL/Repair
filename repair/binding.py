"""Bind the two sides of a 64 MiB capture to the completed bandwidth experiment."""

from .plan import read, require, sha, write
from .selection import SIDES


def bind(path, record):
    if path.exists():
        require(read(path) == record, f"frozen evidence changed at {path}")
    else:
        write(path, record)


def captures(folder, identity):
    require(read(folder / "binding.json") == identity, "heatmap binding changed")
    summary = {}
    for side in SIDES:
        paths = [folder / f"{side}-{i}.json" for i in range(5)]
        runs = [read(p) for p in paths]
        digest = identity["xml"][side]
        require(len({r["capture"] for r in runs}) == 5, "reused capture")
        require(
            all(
                r["uuid"] == digest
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
            model_sha=sha(folder / f"{side}-model.json"),
        )
    return summary


def check_heat(session, case, identity):
    from .plot import load

    require(case.mib == 64 and identity["case"] == case.name, "only the timed 64 MiB pair is eligible")
    path = session / "热图" / f"{case.nodes}x8-{case.op.upper()}.csv"
    event = session / "events" / case.name
    meta = read(event / "audit.json")
    require(
        meta["binding"] == identity
        and meta["model"] == identity["model"]
        and sha(path) == meta["csv_sha"]
        and meta["captures"] == captures(event, identity),
        "heatmap mismatch",
    )
    load(path)

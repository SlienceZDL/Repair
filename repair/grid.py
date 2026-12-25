"""Network occupancy, integrated in time; no proxy from bandwidth or nominal link rates."""

import csv
import math
import re
from collections import defaultdict
from pathlib import Path

from .plan import M, read, require, sha, topology

BINS = 240
FIELDS = ("measured_initial", "measured_final")
SOURCE = "native_msccl"
LEGACY_MODEL = [
    f"model_{side}_{what}" for side in ("initial", "final") for what in ("MiB", "end_ms")
]
HEADER = (
    ["row", "src", "dst", "link_class", "bin", "t_start_ms", "t_end_ms"]
    + [f"{key}_{what}" for key in FIELDS for what in ("MiB", "end_ms")]
    + ["vmax_MiB", "gamma"]
)


LEGACY_HEADER = HEADER[:-2] + LEGACY_MODEL + HEADER[-2:]


def verify_receipt(folder, case, record):
    """Keep the link to the on-site trace plan and native measurement after compression."""
    run = Path(record["path"]).resolve()
    token = record["capture"]
    require(
        run.parent == (folder / "examples/heat/output").resolve()
        and re.fullmatch(r"r[0-9a-f]{14}", run.name)
        and re.fullmatch(r"[0-9a-f]{32}", token),
        "invalid trace location",
    )
    plan_file = run / "jobs" / ("trace-" + token) / "plan.json"
    report_file = run / "reports" / ("trace-" + token + ".json")
    plan, report = read(plan_file), read(report_file)
    ranks = list(range(case.ranks))
    require(
        plan["capture_id"] == token
        and plan["rank_ids"] == ranks
        and plan["warmup_iterations"] == 3
        and plan["timed_iterations"] == 1
        and plan["xml_sha256"] == record["uuid"],
        "wrong trace plan",
    )
    lo, hi = report["global_span_us"]
    require(
        report["status"] == "complete"
        and report["global_complete"] is True
        and report["evidence_kind"] == SOURCE
        and report["aligned_ranks"] == ranks
        and set(report["device_durations_us"]) == set(map(str, ranks))
        and all(math.isfinite(d) and d > 0 for d in report["device_durations_us"].values())
        and list(record["span_bounds_us"]) == [lo, hi]
        and 0 <= lo <= hi
        and math.isfinite(hi)
        and lo - 1e-6 <= record["end_us"] <= hi + 1e-6,
        "incomplete native trace or wrong clock bounds",
    )
    return dict(plan_sha=sha(plan_file), report_sha=sha(report_file))


def check_transfers(record, expected):
    """Require exactly one measured sender and receiver pair per physical XML pass."""
    left = expected.copy()
    require(
        record.get("evidence_kind") == SOURCE and len(record["events"]) == len(left) > 0,
        "incomplete device trace",
    )
    for e in record["events"]:
        require(
            left.pop((e["op"], e["pass"]), None) == (e["src"], e["dst"], e["channel"], e["bytes"]),
            "missing, duplicated or mismatched endpoints",
        )
        finish = e["send_end"] if e["src"] // 8 == e["dst"] // 8 else e["recv_end"]
        require(
            not e.get("segments")
            and 0 <= e["ready"] <= e["start"] <= e["send_end"] <= record["end_us"]
            and 0 <= e["recv_end"] <= record["end_us"]
            and math.isclose(e["end"], max(e["start"], finish), rel_tol=0, abs_tol=1e-6),
            "bad device endpoint timing",
        )


def upper_bound(peak):
    require(math.isfinite(peak) and peak > 0, "empty or nonfinite load")
    unit = 2 if peak <= 18 else (5 if peak < 40 else 10)
    return math.ceil(peak / unit) * unit


def integrate(rows, horizon):
    require(math.isfinite(horizon) and horizon > 0, "bad horizon")
    width = horizon / BINS
    cells = defaultdict(lambda: [0.0] * BINS)
    area = 0.0

    def add(y, a, b, begin_load, end_load):
        nonlocal area
        if a == b:
            return
        require(
            0 <= a < b <= horizon + 1e-6 and min(begin_load, end_load) >= 0,
            "interval outside heatmap",
        )
        area += (begin_load + end_load) * (b - a) / 2
        for j in range(max(0, int(a / width)), min(BINS, math.ceil(b / width))):
            lo, hi = max(a, j * width), min(b, (j + 1) * width)
            if hi > lo:
                middle = ((lo + hi) / 2 - a) / (b - a)
                y[j] += (hi - lo) / width * ((1 - middle) * begin_load + middle * end_load)

    for x in rows:
        y = cells[x["src"], x["dst"]]
        ready, start, end = x["ready"], x["start"], x["end"]
        require(0 <= ready <= start <= end <= horizon + 1e-6 and x["bytes"] > 0, "event bounds")
        left = x["bytes"] / M
        add(y, ready, start, left, left)
        require(not x.get("segments"), "model segments are not device measurements")
        add(y, start, end, left, 0.0)
    require(
        math.isclose(
            math.fsum(math.fsum(v) for v in cells.values()) * width,
            area,
            rel_tol=1e-8,
            abs_tol=1e-10,
        ),
        "area conservation",
    )
    return {k: [float(format(v, ".12g")) for v in col] for k, col in cells.items()}


def grid(path, case, series):
    require(case.mib == 64, "use the timed 64 MiB schedules")
    allowed = {(e["src"], e["dst"]) for e in topology(case.nodes)["directed_links"]}
    return write_measured(path, series, allowed)


def write_measured(path, series, allowed):
    """Both limits and both panels come from just the two selected real invocations."""
    require(
        set(series) == set(FIELDS)
        and all(s.get("evidence_kind") == SOURCE for s in series.values()),
        "expected two native trace series",
    )
    ends = {k: v["end_us"] for k, v in series.items()}
    require(all(math.isfinite(t) and t > 0 for t in ends.values()), "bad completion times")
    t = max(ends.values())
    matrix = {}
    local = {k for k in allowed if k[0] // 8 == k[1] // 8}
    keys = set(local)
    for k in FIELDS:
        events = series[k]["events"]
        require(events and all(x["end"] <= ends[k] + 1e-6 for x in events), "empty or late events")
        require(
            len({(x["op"], x["pass"]) for x in events}) == len(events),
            "duplicate physical transfer",
        )
        matrix[k] = integrate(events, t)
        keys.update(matrix[k])
    require(keys <= allowed and local and keys - local, "bad directed link set")
    peak = max(max(a) for m in matrix.values() for a in m.values())
    vmax = upper_bound(peak)
    zero = [0.0] * BINS
    ordered = sorted(keys, key=lambda p: (p[0] // 8 != p[1] // 8, *p))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(HEADER)
        for idx, (src, dst) in enumerate(ordered, 1):
            for j in range(BINS):
                w.writerow(
                    [
                        idx,
                        src,
                        dst,
                        "intra" if src // 8 == dst // 8 else "inter",
                        j,
                        j * (t / 1000) / BINS,
                        (j + 1) * (t / 1000) / BINS,
                    ]
                    + [
                        q
                        for key in FIELDS
                        for q in (matrix[key].get((src, dst), zero)[j], ends[key] / 1000)
                    ]
                    + [vmax, 0.5]
                )
    tmp.replace(path)
    return dict(
        source=SOURCE, links=len(keys), bins=BINS, peak_MiB=peak, vmax_MiB=vmax, end_us=ends
    )

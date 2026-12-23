"""Network occupancy, integrated in time; no proxy from bandwidth or nominal link rates."""

import csv
import math
from collections import defaultdict

from .plan import M, require, topology

BINS = 240
FIELDS = ("measured_initial", "measured_final", "model_initial", "model_final")
HEADER = (
    ["row", "src", "dst", "link_class", "bin", "t_start_ms", "t_end_ms"]
    + [f"{key}_{what}" for key in FIELDS for what in ("MiB", "end_ms")]
    + ["vmax_MiB", "gamma"]
)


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
            0 <= a < b <= horizon + 1e-6 and min(begin_load, end_load) >= 0, "interval outside heatmap"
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
        if not x["segments"]:
            add(y, start, end, left, 0.0)
            continue
        prev = start
        for a, b, rate in x["segments"]:
            require(prev <= a + 1e-7 and b >= a and rate > 0 and b <= end + 1e-6, "bad rate segment")
            if a > prev:
                add(y, prev, a, left, left)
            remaining = left - (b - a) * rate / M
            require(remaining > -1e-6, "over-delivery")
            add(y, a, b, left, max(0.0, remaining))
            left, prev = max(0.0, remaining), b
        require(left < 1e-6, "incomplete modeled delivery")
    require(
        math.isclose(
            math.fsum(math.fsum(v) for v in cells.values()) * width, area, rel_tol=1e-8, abs_tol=1e-10
        ),
        "area conservation",
    )
    return {k: [float(format(v, ".12g")) for v in col] for k, col in cells.items()}


def grid(path, case, series):
    require(case.mib == 64 and set(series) == set(FIELDS), "four 64 MiB series required")
    ends = {k: v["end_us"] for k, v in series.items()}
    require(all(math.isfinite(t) and t > 0 for t in ends.values()), "bad completion times")
    t = max(ends.values())
    matrix = {}
    allowed = {(e["src"], e["dst"]) for e in topology(case.nodes)["directed_links"]}
    keys = {k for k in allowed if k[0] // 8 == k[1] // 8}
    for k in FIELDS:
        events = series[k]["events"]
        require(events and all(x["end"] <= ends[k] + 1e-6 for x in events), "empty or late events")
        matrix[k] = integrate(events, t)
        keys.update(matrix[k])
    require(keys <= allowed and len(keys) > case.nodes * 56, "bad directed link set")
    for side in ("initial", "final"):

        def ids(k, side=side):
            return sorted(
                (e["op"], e["pass"], e["src"], e["dst"], e["channel"], e["bytes"])
                for e in series[k + "_" + side]["events"]
            )

        model = ids("model")
        require(
            ids("measured") == model and len({v[:2] for v in model}) == len(model),
            "missing, duplicated or mismatched endpoints",
        )
    peak = max(max(a) for m in matrix.values() for a in m.values())
    require(peak > 0, "empty load")
    unit = 2 if peak <= 18 else (5 if peak < 40 else 10)
    vmax = math.ceil(peak / unit) * unit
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
    return dict(links=len(keys), bins=BINS, peak_MiB=peak, vmax_MiB=vmax, end_us=ends)

"""Deterministic first-feasible screening. Replay the same search to audit a shortened run."""

from collections import defaultdict

from .nic_catalog import catalog
from .nic_select import matches, solve_curve
from .plan import require
from .selection import group_cases
from .targets import decimal, near


def candidates(case, buffers, point, target):
    """Yield only missing endpoints. The caller inserts each measured median before resuming."""
    doc = catalog()
    parents = defaultdict(list)
    for edge, info in doc["pairs"].items():
        initial, final = edge.split("|")
        if doc["items"][final]["group"] == case.group:
            parents[final].append((case.mib not in info["source_mib"], -info["score"], initial))
    for edges in parents.values():
        edges.sort()

    def priority(n):
        # Order only. Other sizes and other legal channel counts remain eligible.
        width = doc["items"][n]["channels"]
        return (parents[n][0][0], (4, 8, 2, 1).index(width), parents[n][0][1], n)

    finals = sorted(parents, key=priority)
    for b in buffers:
        table = point.setdefault(str(b), {})
        for final in finals:
            if final not in table:
                yield b, final
            if near(table[final], target):
                for _, _, initial in parents[final]:
                    if initial not in table:
                        yield b, initial


def conflict(cases, reports):
    """Find an infeasible interval ending at the first unreachable size."""
    end = next(i for i, c in enumerate(cases) if not reports[c.name]["reachable"])
    suffix = None
    for i in range(end, -1, -1):
        choices = {
            (decimal(m["x"]), decimal(f["y"]))
            for f in reports[cases[i].name]["finals"]
            for m in f["matches"]
        }
        if suffix is not None:
            choices = {(x, y) for x, y in choices if any(x < u and y < v for u, v in suffix)}
        if not choices:
            # Changing any size outside this interval cannot fix it.
            return cases[i : end + 1]
        suffix = choices
    raise AssertionError("forward and backward reachability disagree")


def search(cases, buffers, reference, measure):
    """Prefer a complete in-band curve. Reuse the same iterators if that is impossible."""
    group = cases[0].group
    require(len(cases) == 1 or cases == group_cases(group), "expected one size or a full group")
    points = {c.name: {} for c in cases}
    pending = {c.name: candidates(c, buffers, points[c.name], reference[c.name]) for c in cases}

    def advance(c):
        pair = next(pending[c.name], None)
        if pair is None:
            return False
        b, name = pair
        value = measure(c, b, name)
        decimal(value)
        points[c.name][str(b)][name] = value
        return True

    def try_curve(*, require_ratio):
        for c in cases:
            # On fallback check the already timed pairs before requesting another launch.
            while not matches(
                c, points[c.name], reference[c.name], partial=True, require_ratio=require_ratio
            )["eligible_pairs"]:
                if not advance(c):
                    return False  # no valid pair for this size at any enabled buffer
        if len(cases) == 1:
            return True
        previous = None
        while True:
            record = solve_curve(group, points, reference, "first", require_ratio=require_ratio)
            if record["selected"]:
                return True
            # Rotate within the conflict. Check for success after every new endpoint.
            window = list(reversed(conflict(cases, record["report"])))
            if previous in window:
                start = window.index(previous) + 1
                window = window[start:] + window[:start]
            previous = next((c for c in window if advance(c)), None)
            if previous is None:
                return False  # even exhausting this interval cannot connect its endpoints

    if not try_curve(require_ratio=True):
        try_curve(require_ratio=False)
    return points

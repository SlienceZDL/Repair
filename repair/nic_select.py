"""Select matched historical schedules using screen measurements only."""

from fractions import Fraction

from .nic_catalog import catalog, key, names
from .plan import require
from .selection import group_cases
from .targets import decimal, near

BOUNDS = {"ag": [115, 130], "ar": [120, 140]}


def in_band(op, x, y):
    lo, hi = BOUNDS[op]
    return lo * decimal(x) <= 100 * decimal(y) <= hi * decimal(x)


def matches(case, medians, target):
    """Include every eligible final even when there is no matching initial."""
    pairs = catalog()["pairs"]
    finals = []
    best = None
    for b, table in medians.items():
        require(
            set(table) == set(names(case.group))
            and int(b) in (case.cap, case.cap // 2, case.cap // 4),
            "incomplete screen",
        )
        for entry, y in table.items():
            delta = abs(decimal(y) - decimal(target))
            if best is None or delta < best[0]:
                best = (delta, entry, int(b), y)
            if not near(y, target):
                continue
            candidates = []
            for name, x in table.items():
                if name == entry or not in_band(case.op, x, y):
                    continue
                candidates.append(dict(initial=name, x=x, score=pairs[key(name, entry)]["score"]))
            candidates.sort(key=lambda a: (-a["score"], a["initial"]))
            finals.append(dict(buf=int(b), final=entry, y=y, matches=candidates))
    require(best is not None, "empty screen")
    return dict(
        target=target,
        nearest=dict(name=best[1], buf=best[2], y=best[3]),
        finals=finals,
        eligible_pairs=sum(len(f["matches"]) for f in finals),
    )


def objective(pair, target):
    measured = Fraction(decimal(pair["y"]))
    goal = Fraction(decimal(target))
    return (-Fraction(str(pair["score"])), abs(measured - goal) / goal, -measured)


def optimize(group, points, reference):
    """Exact dynamic program over the six sizes. State = endpoint of a reachable prefix."""
    cases = group_cases(group)
    require(set(points) == {c.name for c in cases}, "need all six screens")
    previous = [((0, 0, 0), (), 0, 0, [])]
    reports = {}
    for c in cases:
        report = matches(c, points[c.name], reference[c.name])
        current = []
        for f in report["finals"]:
            for m in f["matches"]:
                x, y = decimal(m["x"]), decimal(f["y"])
                # Only the cheapest prefix at a fixed endpoint can improve a suffix.
                valid = (p for p in previous if p[2] < x and p[3] < y)
                parent = min(valid, key=lambda p: p[:2], default=None)
                m["reachable"] = parent is not None
                if not parent:
                    continue
                pair = dict(**m, buf=f["buf"], final=f["final"], y=f["y"])
                cost = tuple(
                    a + b for a, b in zip(parent[0], objective(pair, report["target"]), strict=True)
                )
                tie = (*parent[1], (-pair["buf"], pair["final"], pair["initial"]))
                current.append((cost, tie, x, y, parent[4] + [pair]))
        report["reachable"] = len(current)
        report["status"] = (
            "ok"
            if current
            else "reference"
            if not report["finals"]
            else "ratio"
            if not report["eligible_pairs"]
            else "order"
            if previous
            else "blocked"
        )
        reports[c.name] = report
        previous = current
    result = {}
    if previous:
        for case, pair in zip(cases, min(previous, key=lambda p: p[:2])[4], strict=True):
            result[case.name] = dict(
                **pair,
                similarity=catalog()["pairs"][key(pair["initial"], pair["final"])],
            )
    return dict(group=group, report=reports, selected=result)

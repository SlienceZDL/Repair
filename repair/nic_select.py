"""Select only directed solver pairs, using in-place screen measurements only."""

from fractions import Fraction

from .nic_catalog import catalog, key, names
from .plan import require
from .selection import group_cases
from .targets import decimal, near

BOUNDS = {"ag": [115, 130], "ar": [120, 140]}


def in_band(op, x, y):
    lo, hi = BOUNDS[op]
    return lo * decimal(x) <= 100 * decimal(y) <= hi * decimal(x)


def measured_pairs(case, medians, target, *, partial=False):
    """Source size is provenance, never a filter on the measurement size."""
    subset = set(names(case.group))
    for b, table in medians.items():
        require(
            (set(table) <= subset if partial else set(table) == subset)
            and int(b) in (case.cap, case.cap // 2, case.cap // 4),
            "incomplete screen",
        )
        for value in table.values():
            decimal(value)
        for pair_id, info in catalog()["pairs"].items():
            a, z = pair_id.split("|")
            if a not in table or z not in table:
                continue
            x, y = table[a], table[z]
            yield dict(
                pair_id=info["pair_id"],
                initial=a,
                final=z,
                buf=int(b),
                x=x,
                y=y,
                score=info["score"],
                source_mib=info["source_mib"],
                near_target=near(y, target),
                ratio_ok=in_band(case.op, x, y),
            )


def matches(case, medians, target, *, partial=False, require_ratio=True):
    rows = list(measured_pairs(case, medians, target, partial=partial))
    require(rows or partial, "empty screen")

    def order(r):
        # The fallback also removes the ratio tie-break from the diagnostic ranking.
        miss = require_ratio and not r["ratio_ok"]
        return (-decimal(r["y"]), miss, -r["score"], -r["buf"], r["pair_id"])

    fastest = min(rows, key=order, default=None)
    if partial:
        # An out-of-band Final can be ruled out without timing any of its parents.
        ends = {k.split("|")[1] for k in catalog()["pairs"]}
        observed = [
            dict(name=n, buf=int(b), y=y)
            for b, table in medians.items()
            for n, y in table.items()
            if n in ends
        ]
        nearest = min(
            observed,
            key=lambda r: (abs(decimal(r["y"]) - decimal(target)), -r["buf"], r["name"]),
            default=None,
        )
    else:
        best = min(rows, key=lambda r: (abs(decimal(r["y"]) - decimal(target)), order(r)))
        nearest = dict(name=best["final"], buf=best["buf"], y=best["y"])
    finals = {}
    for r in rows:
        if not r["near_target"]:
            continue
        entry = finals.setdefault(
            (r["buf"], r["final"]), dict(buf=r["buf"], final=r["final"], y=r["y"], matches=[])
        )
        if r["ratio_ok"] or not require_ratio:
            parent = {k: r[k] for k in ("initial", "x", "score", "source_mib", "pair_id")}
            if partial:
                parent["ratio_ok"] = r["ratio_ok"]
            entry["matches"].append(parent)
    return dict(
        target=target,
        fastest=fastest,
        nearest=nearest,
        finals=list(finals.values()),
        eligible_pairs=sum(len(f["matches"]) for f in finals.values()),
    )


def objective(pair, target):
    measured = Fraction(decimal(pair["y"]))
    goal = Fraction(decimal(target))
    return (-measured, -Fraction(str(pair["score"])), abs(measured - goal) / goal)


def optimize(group, points, reference, policy="strict"):
    """Resolve a finished screen. The online search proves exhaustion before relaxing."""
    result = solve_curve(group, points, reference, policy, require_ratio=True)
    if policy != "first":
        return result
    if result["selected"]:
        return dict(**result, ratio_fallback=False)
    fallback = solve_curve(group, points, reference, policy, require_ratio=False)
    return dict(
        **fallback,
        ratio_fallback=True,
        preferred_status={name: r["status"] for name, r in result["report"].items()},
    )


def solve_curve(group, points, reference, policy, *, require_ratio):
    """Exact dynamic program over the six sizes. State = endpoint of a reachable prefix."""
    require(policy in ("strict", "fastest", "first"), "unknown policy")
    require(require_ratio or policy == "first", "only early stopping can drop the ratio band")
    cases = group_cases(group)
    require(set(points) == {c.name for c in cases}, "need all six screens")
    previous = [((0, 0, 0), (), 0, 0, [])]
    reports = {}
    for c in cases:
        report = matches(
            c,
            points[c.name],
            reference[c.name],
            partial=policy == "first",
            require_ratio=require_ratio,
        )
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
        if not points[c.name]:
            status = "skipped"
        elif current:
            status = "ok"
        elif not report["finals"]:
            status = "reference"
        elif not report["eligible_pairs"]:
            status = "ratio" if require_ratio else "unpaired"
        else:
            status = "order" if previous else "blocked"
        report["status"] = status
        reports[c.name] = report
        previous = current
    curve = min(previous, key=lambda p: p[:2])[4] if previous else []
    chosen = [reports[c.name]["fastest"] for c in cases] if policy == "fastest" else curve
    result = {}
    if chosen:
        for case, pair in zip(cases, chosen, strict=True):
            meta = catalog()["pairs"][key(pair["initial"], pair["final"])]
            similarity = {k: v for k, v in meta.items() if k not in ("source_mib", "pair_id")}
            result[case.name] = dict(**pair, similarity=similarity)
    return dict(group=group, policy=policy, report=reports, selected=result)

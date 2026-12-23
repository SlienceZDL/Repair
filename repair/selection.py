"""Choose whole curves on selection launches. Never fit or alter holdout measurements."""

import csv
from decimal import Decimal
from fractions import Fraction
from statistics import median

from .plan import CASES, SIZES, M, require, write
from .targets import GROUPS, LIMIT_PCT, decimal, near

RACE_ROUNDS = 5
SIDES = ("initial", "final")


def group_cases(group):
    return [CASES[f"{group}-{size}"] for size in SIZES]


def medians(screen):
    order = screen["order"]
    require(
        len(set(order)) == len(order)
        and set(order) == set(screen["scores"]) == set(screen["controls"]),
        "incomplete race",
    )
    points = {}
    for n in order:
        samples = [screen[field][n] for field in ("controls", "scores")]
        for series in samples:
            require(len(series) == RACE_ROUNDS and all(decimal(x) > 0 for x in series), "timing count")
        points[n] = tuple(median(series) for series in samples)
    return points


def optimize(group, points, reference):
    """Each state ends at a specific trial. Future feasibility depends only on this endpoint."""
    cases = group_cases(group)
    require(set(points) == {c.name for c in cases}, "selection needs all six sizes")
    states = []
    diagnostics = {}
    for i, c in enumerate(cases):
        choices = points[c.name]
        require(choices, "empty candidate set")
        target = reference[c.name]
        next_states, flags = [], {}
        for index, (trial, (x, y)) in enumerate(choices.items()):
            a, b = decimal(x), decimal(y)
            reason = "below" if b < decimal(target) else "above"
            if near(y, target):
                predecessors = [(prod, path) for prod, path, px, py in states if px < a and py < b]
                if not i:
                    predecessors = [(Fraction(1), ())]
                if predecessors:
                    # A lexicographic tie on plan indices is independent of JSON key ordering.
                    product, prefix = min(predecessors, key=lambda v: (-v[0], v[1]))
                    next_states.append((product * Fraction(b), (*prefix, index), a, b))
                    reason = "reachable"
                else:
                    reason = "order" if states else "blocked"
            flags[trial] = reason
        best = max(choices, key=lambda n: choices[n][1])
        diagnostics[c.name] = dict(
            target=target,
            flags=flags,
            fastest=best,
            best_final=choices[best][1],
            reachable=len(next_states),
        )
        states = next_states
    winners = {}
    if states:
        path = min(states, key=lambda s: (-s[0], s[1]))[1]
        winners = {c.name: tuple(points[c.name])[index] for c, index in zip(cases, path, strict=True)}
    return dict(winners=winners, diagnostics=diagnostics, tolerance_pct=LIMIT_PCT)


def assess_point(x, y, target, prev):
    a, b = decimal(x), decimal(y)
    goal = decimal(target)
    status = "near" if near(b, goal) else ("above" if b > goal else "below")
    issues = [] if status == "near" else [status]
    steps = ["", ""]
    if prev:
        for j, (label, val) in enumerate(zip(SIDES, (a, b), strict=True)):
            steps[j] = str(val - prev[j])
            if val <= prev[j]:
                issues.append(label + "_not_increasing")
    return (a, b), status, steps, issues


def report(folder, reference, measured):
    """Use only the independent, receipt-checked results in the final acceptance table."""
    require(set(measured) == set(CASES) == set(reference), "need all 24 formal workloads")
    rows, failures, unstable = [], [], []
    counts = dict(near=0, initial_up=0, final_up=0)
    for g in GROUPS:
        prev = None
        for c in group_cases(g):
            name, pair, stats, selected = measured[c.name]
            x, y = (stats[s]["median"] for s in SIDES)
            prev, status, steps, issues = assess_point(x, y, reference[c.name], prev)
            goal = decimal(reference[c.name])
            b = prev[1]
            counts["near"] += int(status == "near")
            for side, step in zip(SIDES, steps, strict=True):
                if step and Decimal(step) > 0:
                    counts[side + "_up"] += 1
            if issues:
                failures.append(dict(case=c.name, issues=issues))
            if any(stats[s]["cv"] > 0.05 for s in SIDES):
                unstable.append(c.name)
            side = pair["sides"]["final"]
            rows.append(
                [
                    g,
                    c.mib * M,
                    name,
                    pair["buf"] * M,
                    side["xml"],
                    str(goal),
                    x,
                    y,
                    f"{(b - goal) * 100 / goal:.6f}",
                    status,
                    *steps,
                    *(f"{stats[s]['cv'] * 100:.4f}" for s in SIDES),
                    selected["medians"][name],
                    max(selected["medians"].values()),
                    "FAIL" if issues else "PASS",
                ]
            )
    path = folder / "修复" / "A100-comparison.csv"
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".part")
    with temp.open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(
            "group size_bytes trial NCCL_BUFFSIZE final_xml_sha256 target_GBs initial_GBs final_GBs deviation_pct band delta_initial_GBs delta_final_GBs initial_cv_pct final_cv_pct race_final_GBs race_max_GBs status".split()
        )
        table.writerows(rows)
    temp.replace(path)
    result = dict(
        passed=not failures,
        counts=counts,
        failures=failures,
        cv_over_5pct=unstable,
        tolerance_pct=LIMIT_PCT,
    )
    write(path.with_name("assessment.json"), result)
    print("A100", "PASS" if not failures else "FAIL", counts, failures, "CV > 5%", unstable, flush=True)
    return result

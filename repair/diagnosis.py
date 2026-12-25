"""Read the retained per-link reports without loading an entire fit history."""

import json
from collections import Counter

from .plan import M, read, require


def rows(path):
    """Stream the top-level component array, including a row crossing a block."""
    parser = json.JSONDecoder()
    with path.open() as f:
        data = f.read(M).lstrip()
        require(data.startswith("["), "expected a component list")
        pos, first = 1, True
        while True:
            while pos == len(data) or data[pos].isspace():
                if pos == len(data):
                    data, pos = f.read(M), 0
                    require(data, "truncated component list")
                else:
                    pos += 1
            if data[pos] == "]":
                require(not data[pos + 1 :].strip() and not f.read().strip(), "trailing component data")
                return
            if not first:
                require(data[pos] == ",", "missing component separator")
                pos += 1
                first = True
                continue
            while True:
                try:
                    row, pos = parser.raw_decode(data, pos)
                    break
                except json.JSONDecodeError:
                    rest = f.read(M)
                    if not rest:
                        raise
                    data, pos = data[pos:] + rest, 0
            require(isinstance(row, dict), "unexpected component record")
            yield row
            first = False


def bucket(e):
    for n in (10, 15, 20, 30, 50, 100):
        if e <= n / 100:
            return f"<={n}%"
    return ">100%"


def stats(records):
    fits, errors, confirmations, scopes, width = (Counter() for _ in range(5))
    worst = []
    counts = {}
    for row in records:
        if "summary" in row:
            counts[row["identity"]] = len(row["summary"])
        if "fit_status" not in row:
            continue
        status, flow = row["fit_status"], row["flow_id"]
        fits[status] += 1
        n = counts.get(row["identity"])
        group = "unknown" if not n else "single" if n == 1 else "2-16" if n <= 16 else ">16"
        width[group + "/" + status] += 1
        if status in ("poor_fit", "unidentifiable"):
            fields = flow.split(":")
            scope = "local"
            if fields[0] in ("send", "rrc"):
                a, b = int(fields[1]) // 8, int(fields[2]) // 8
                scope = "inter" if a != b else f"intra-node-{a}"
            scopes[scope] += 1
            diag = row.get("diagnostics") or [{}]
            error = diag[0].get("max_relative_error")
            errors[bucket(error) if error is not None else "unidentifiable"] += 1
            if error is not None:
                worst.append((error, flow, row["identity"]))
                worst.sort(reverse=True)
                del worst[10:]
        if status == "needs_confirmation":
            for d in row.get("diagnostics", ()):
                if "confirmation_relative_residuals" in d:
                    r = d["confirmation_relative_residuals"]
                    confirmations["<3 points" if len(r) < 3 else bucket(max(map(abs, r)))] += 1
    return dict(
        fit_rows=fits,
        by_mode_width=width,
        poor_scope=scopes,
        poor_max_error=errors,
        pending_confirmation_segments=confirmations,
        worst_fits=[dict(error=x, flow=f, identity=key) for x, f, key in worst],
    )


def diagnose(root):
    projection = root / "reports/subtopology.json"
    if projection.is_file():
        doc = read(projection)
        print(
            "per_link_reuse",
            json.dumps(
                dict(
                    status=doc["status"],
                    source=doc.get("source"),
                    parent=doc.get("parent"),
                    reused_services=doc.get("services", 0),
                    required_services=doc["required_services"],
                    modes=doc.get("concurrent_modes", 0),
                    checks=len(doc["checks"]),
                    reason=doc.get("reason"),
                    skipped=len(doc["skipped"]),
                )
            ),
        )
    totals = Counter()
    for p in (root / "models/probe-sessions").glob("round-*/sample-filter.json"):
        for entry in read(p)["jobs"].values():
            totals["raw"] += len(entry["raw"])
            totals["flagged"] += len(entry["flagged"])
            totals["selected"] += len(entry["selected"])
            totals["insufficient_rounds"] += int(len(entry["selected"]) < 10)
    if totals:
        print("launch_vectors", json.dumps(totals))
    for path in sorted((root / "reports").glob("refit-*.json")):
        doc = read(path)
        windows = doc.pop("windows")
        doc["rejected"] = Counter(row["rejected"] for row in windows if "rejected" in row)
        doc["spike_replacements"] = sum(
            1 for w in windows if w.get("isolated_spike", {}).get("replaced")
        )
        print(path.name, json.dumps(doc))
    with (root / "events.jsonl").open() as stream:
        for line in stream:
            item = json.loads(line)
            if item["kind"] in ("per_link_plan", "bounded_modes", "bounded_modes_skipped"):
                record = item["data"]
                record.pop("vectors", None)
                print(item["kind"], json.dumps(record))
    for path in sorted((root / "reports").glob("per-link-*.json")):
        doc = read(path)
        print(
            path.name,
            doc["status"],
            "modes",
            doc["qualified_modes"],
            "/",
            doc["requested_modes"],
            "direct missing",
            len(doc["missing"]),
            "observations",
            doc["observations"],
            "confirmations",
            doc["confirmations"],
        )
    for path in sorted((root / "models").glob("cost-*-components.json")):
        print(path.name, json.dumps(stats(rows(path)), sort_keys=True))

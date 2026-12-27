"""A separate release index for latency experiments. Legacy survey IDs are immutable."""

from collections import defaultdict
from functools import lru_cache
from zipfile import ZipFile

from . import survey_data as sd
from .plan import CASES, require, sha
from .survey_worker import SWEEP

CAT = sd.ROOT / "latency-catalog.csv"
JOBS = sd.ROOT / "latency-jobs.csv"
CHECKS = sd.ROOT / "latency-checks.csv"
PACK = sd.ROOT / "vericcl-latency.zip"
HASHES = (
    "daa0503b09c5980719ca1b6e78d0e06453ef35538881c2fe448d3963c770b728",
    "a5545cee3d08b5b79f07a0aa2492b7f816d7c5c83ffe5d4955d061b44459f4e6",
    "0826c4082fc082b8172dbe66e7c2d379fd4fb79da6c76ae351db4168b2bf3dcc",
    "ab9f120412be6b934d2d387b377621349912d6d33f1c59c4f212537a685fcbb4",
)
CONTROLS = ("S009", "S011", "S012", "S014", "S028", "S030")
ANCHORS = ("V001", "V016", "V006", "V015", "V159", "V175")
PROTOCOL = "latency-v1"


@lru_cache
def release():
    require(tuple(sha(f) for f in (CAT, JOBS, CHECKS, PACK)) == HASHES, "modified latency release")
    items = {x["id"]: x for x in sd.read_csv(CAT)}
    ledger = sd.read_csv(JOBS)
    old = sd.catalog()
    require(
        len(items) == len(sd.read_csv(CAT)) == len({r["sha256"] for r in items.values()}),
        "XML identity",
    )
    with ZipFile(PACK) as z:
        require(sorted(z.namelist()) == sorted(r["member"] for r in items.values()), "members")
    for i, r in items.items():
        require(r["source"] == "latency" and sd.candidate(r) and i.startswith("V"), "candidate")
        require((i in old) == (r["reused"] == "1"), "old ID")
        if i in old:
            require(all(r[k] == old[i][k] for k in ("name", "group", "sha256")), "old XML changed")
        sd.validate(r, sd.xml(r))
    proofs = sd.read_csv(CHECKS)
    require(
        len(proofs) == len(items) * len(SWEEP)
        and {
            (r["id"], int(r["mib"]))
            for r in proofs
            if r["safety"] == "valid"
            and r["buffers"] == "4|16"
            and r["sha256"] == items[r["id"]]["sha256"]
        }
        == {(i, m) for i in items for m in SWEEP},
        "symbolic checks",
    )
    require(
        len({r["job"] for r in ledger}) == len(ledger)
        and {r["case"] for r in ledger} == set(CASES),
        "incomplete solve grid",
    )
    roles = defaultdict(list)
    pilot = set(ANCHORS) | {"V009", "V206"}
    for trial in ledger:
        c = CASES[trial["case"]]
        changed = trial["initial"] != trial["final"]
        require(
            changed == (trial["adopted"] == "1") and int(trial["buffer_mib"]) == c.cap,
            "repair provenance",
        )
        for side in ("initial", "final"):
            i = trial[side]
            item = items[i]
            require(
                item["sha256"] == trial[side + "_sha256"] and item["group"] == c.group,
                "trial binding",
            )
            roles[i].append((trial["job"], side))
            if c.mib == 4:
                pilot.add(i)
    require(roles.keys() == items.keys() and pilot <= items.keys(), "unbound XMLs")
    for i in CONTROLS:
        r = old[i]
        require(sd.candidate(r), "ineligible control")
        sd.validate(r, sd.xml(r))
        items[i] = r
        pilot.add(i)
    return items, ledger, dict(roles), pilot

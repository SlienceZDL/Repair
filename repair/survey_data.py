"""Frozen survey inputs. Only raw XMLs in pinned archives are executable."""

import csv
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from . import nic_catalog as nc
from . import rail
from .nicxml import MAX_TBS, thread_blocks
from .plan import CASES, OPS, SIZES, M, require, sha
from .survey_worker import SWEEP

ROOT = nc.ARCHIVE.parent
PACK = ROOT / "syccl-survey.zip"
INDEX = ROOT / "survey-catalog.csv"
QUEUES = ROOT / "survey-queues.csv"
CATSHA = "77b72359054be14284d8c3eea33eec8865a0ae5d91ad76207f6b22b587b92f9e"
QSHA = "dac14056575ea907cff52ef34268c55f9d1b780174edbd8fd3141544a85ab123"
PACKSHA = "87ce7eafd71d4f6ca5b0097f4cb65efdb89140b638c1d11cd6f06ad6100d79a2"
PAIR_CODES = ("01", "23", "02", "13", "03", "12")
REPEATS = 5
PROTOCOL = "survey-v1"


def codes(group, both):
    if CASES[group + "-4"].nodes == 4:
        return ("0123",)
    return PAIR_CODES + tuple(x[::-1] for x in PAIR_CODES) if both else PAIR_CODES


def buffer(group, profile):
    require(profile in ("cap", "4", "16"), "buffer profile")
    return CASES[group + "-4"].cap if profile == "cap" else int(profile)


def read_csv(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f, strict=True))
    require(all(None not in r and None not in r.values() for r in rows), f"damaged {path.name}")
    return rows


def save(path, rows):
    rows = list(rows)
    require(rows and path.suffix == ".csv", "missing CSV data")
    atomic(path, lambda f: write_rows(f, rows))


def write_rows(f, rows):
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)


def atomic(path, put):
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, suffix=path.suffix, delete=False, newline=""
    ) as f:
        try:
            put(f)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def excluded(r):
    flags = []
    if int(r["max_tbs"]) > MAX_TBS:
        flags.append("TB")
    if any(m * M % (4 * int(r["chunks"])) for m in SWEEP):
        flags.append("FP32")
    return "+".join(flags)


def candidate(r):
    return not excluded(r) and int(r["channels"]) in (1, 2, 4, 8)


@lru_cache
def catalog():
    require(sha(INDEX) == CATSHA and sha(QUEUES) == QSHA, "wrong survey catalog")
    rows = read_csv(INDEX)
    require(
        len({r["sha256"] for r in rows}) == len({r["id"] for r in rows}) == len(rows) == 237,
        "XML IDs",
    )
    return {r["id"]: r for r in rows}


def xml(r):
    archive = {
        "latency": ROOT / "vericcl-latency.zip",
        "test": PACK,
        "ablation": PACK,
        "rail": nc.RAIL_ARCHIVE,
        "pairs": nc.ARCHIVE,
    }[r["source"]]
    with ZipFile(archive) as z:
        raw = z.read(r["member"])
    require(nc.digest(raw) == r["sha256"], "XML digest")
    return raw


def validate(r, raw):
    case = CASES[r["group"] + "-4"]
    root = ET.fromstring(raw)
    chunks = int(root.get("nchunksperloop"))
    require(
        root.tag == "algo"
        and root.get("coll") == OPS[case.op]
        and root.get("inplace") == "1"
        and root.get("proto") == "Simple"
        and chunks == int(r["chunks"]) > 0
        and (case.op != "ag" or chunks % case.ranks == 0)
        and 1 <= int(root.get("nchannels")) == int(r["channels"])
        and int(root.get("minBytes", "0")) <= min(SWEEP) * M
        and max(SWEEP) * M < int(root.get("maxBytes"))
        and max(thread_blocks(raw, case)) == int(r["max_tbs"])
        and max(len(tb) for gpu in root for tb in gpu) == int(r["max_tb_steps"]) <= 256,
        "XML shape",
    )
    require(all(s in SWEEP for s in SIZES), "sweep coverage")


def verify(deep=False):
    require(sha(PACK) == PACKSHA, "SyCCL archive")
    native = {**nc.historical()["items"], **nc.rail()["items"]}
    rows = list(catalog().values())
    require(
        {r["name"][:-4]: r["sha256"] for r in rows if r["id"][0] == "V"}
        == {name: v["sha256"] for name, v in native.items()},
        "VeriCCL coverage",
    )
    with ZipFile(PACK) as z:
        require(
            sorted(z.namelist()) == sorted(r["name"] for r in rows if r["id"][0] == "S"),
            "SyCCL coverage",
        )
    require(
        {r["name"][:-4] for r in rows if int(r["seven"])} == rail.matching_queues(),
        "original seven",
    )
    rail.references()
    if deep:
        for r in rows:
            validate(r, xml(r))
    return rows

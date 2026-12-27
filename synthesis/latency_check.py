"""Replay the final XML bytes for every doubling size used by nccl-tests."""

import sys
import tempfile
from pathlib import Path

from recheck import safety

from repair.plan import HOSTS, OPS, Case, require, sha
from repair.survey_worker import SWEEP


class SweepCase(Case):
    def __post_init__(self):
        require(self.op in OPS and self.nodes in HOSTS and self.mib in SWEEP, "invalid sweep point")


def main():
    digest, group, mib = sys.argv[1:]
    op, scale = group.split("-")
    case = SweepCase(op, int(scale[0]), int(mib))
    path = Path("review") / (digest + ".xml")
    require(case.group == group and sha(path) == digest, "XML binding")
    raw = path.read_bytes()
    for buf in (4, 16):
        with tempfile.TemporaryDirectory() as tmp:
            safety(Path(tmp), case, raw, buf)
    print(digest, group, mib, "PASS", flush=True)


if __name__ == "__main__":
    main()

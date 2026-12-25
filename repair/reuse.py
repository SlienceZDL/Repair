"""Discover only sealed calibration parents in the controller's frozen session."""

from vericcl.errors import VeriCCLError
from vericcl.performance.serialization import load_model
from vericcl.verification.online.subtopology import SubtopologySource

from .plan import CASES, HOSTS, PIN, read, require


def sources(root, case, buf):
    """Read one candidate at a time. Never open the archived native evidence."""
    from .solve import inputs_at, pair

    session = root.parents[2]
    config = read(session / "config.json")
    require(config["revision"] == PIN, "calibration session revision changed")
    current = read(session / f"site-{case.nodes}.json")
    profile = config["profile"]
    paths = []
    for nodes in HOSTS:
        site = session / f"site-{nodes}.json"
        if nodes < case.nodes or not site.is_file():
            continue
        old = read(site)
        if not all(
            old.get(h) == current.get(h)
            and current[h]["ip"] == config["hosts"][h]
            and current[h]["manifest"] == config["manifest"]
            for h in HOSTS[case.nodes]
        ):
            print("skip incompatible deployment", nodes, flush=True)
            continue
        for c in CASES.values():
            if c.nodes != nodes or c.op != case.op:
                continue
            for trial in c.trials("pilot" if profile == "pilot" else "extended"):
                folder = session / "cases" / c.name / trial.name
                receipt = folder / "pair.json"
                if trial.buf == buf and folder != root and receipt.is_file():
                    paths.append((c, trial, folder, receipt.stat().st_mtime_ns))
    # Prefer recent same-scale evidence (including new concurrency vectors).
    # File time only orders candidates. Each curve retains its own measurement age.
    for c, trial, folder, _ in sorted(paths, key=lambda r: (r[0].nodes, -r[3])):
        label = f"{c.name}/{trial.name}"
        try:
            receipt = pair(folder, c, *trial.args(profile))
            inputs = inputs_at(folder)
            model = load_model(folder / "model.json")
            require(model.version == receipt["model"], "mismatched model version")
        except (OSError, ValueError, KeyError, TypeError, VeriCCLError) as error:
            print("skip invalid calibration parent", label, str(error), flush=True)
            continue
        yield SubtopologySource(inputs, model, label=label)

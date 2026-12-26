"""Run one offline VeriCCL solve job. No templates, timing fixtures or XML edits."""

import argparse
import hashlib
import json
import socket
import tempfile
import time
import zipfile
from fractions import Fraction
from pathlib import Path

from vericcl.execution.context import RunContext, finalize_run
from vericcl.input.loader import load_request
from vericcl.tuning.resynthesis import ResynthesisRequest, resynthesize_branch
from vericcl.tuning.strategies import RepairContext
from vericcl.workflow_v5 import PrimaryWorkflow

from repair.plan import CASES, PIN, M, documents, require, write

WIDTHS = (1, 2, 4, 8)


def config(case, buf, strategy, tiles, new_tiles):
    # Tile count is a search variable here. There is no per-link probe size floor.
    conf = documents(case, buf, case.tile_counts[0])
    tile_bytes = case.total // (8 if case.op == "ar" else 1)
    size = tile_bytes // tiles
    sk = conf["sketch"]
    sk["hyperparameters"]["slice_size_bytes"] = size
    sk["calibration"] = dict(enabled=False, granularity="per_link")
    sk["trace_and_measure"]["enabled"] = False
    sk["solver"].update(
        cpu_budget=1,
        max_threads_per_model=1,
        max_parallel_models=1,
        per_model_timeout_s=15,
        max_channels=8,
        channel_candidates=list(WIDTHS),
    )
    sk["budgets"].update(
        max_tuning_rounds=1, max_repair_per_round_s=120, max_repair_total_s=120, max_run_wall_s=600
    )
    sk["symbolic"]["loop_iterations"] = max(
        3, tile_bytes // min(tiles, new_tiles) // (buf * M // 2)
    )
    sk["repair"].update(analysis_batch_size=3, candidate_batch_size=2, refinement_factors=[2, 4])
    conf["atom"]["strategies"]["symmetric_sketch"] = strategy
    conf["runtime"]["xml_size_range"] = dict(min_bytes=4 * M, max_bytes=2048 * M + 1)
    return conf


class Search(PrimaryWorkflow):
    """Limit only the seed parameters. Expansion runs on the verified incumbent."""

    def _initial_parameter_candidates(self, inputs, lowering, lease, variants=()):
        if inputs.solver.max_channels == self.seed_width:
            yield from super()._initial_parameter_candidates(inputs, lowering, lease, variants)

    def tuning(self):
        self.initial = (self.best, self.best_inputs, self.best_record)
        return super().tuning()

    def tuning_round(self):
        if self.mode == "local":
            return super().tuning_round()
        before = self.best
        size = self.new_size
        kind = (
            "structure" if size == self.best_inputs.hyperparameters.slice_size_bytes else self.mode
        )
        request = ResynthesisRequest(
            kind,
            "Search the requested channel and partition domain",
            slice_bytes=None if kind == "structure" else size,
            channels=self.target_width,
        )
        with self.stage("repair") as lease:
            ctx = RepairContext(
                self.lowering(self.best_inputs, lease), request_inputs=self.original
            )
            candidates = []
            stream = resynthesize_branch(before, request, ctx)
            try:
                for item in stream:
                    require(item.incumbent is before, "wrong parent")
                    trial = item.candidate
                    entry = (
                        trial,
                        item.context.inputs,
                        self.store(trial, item.context.inputs, kind + "_repair"),
                    )
                    if trial.can_execute and self._eligible_channels(trial):
                        candidates.append(entry)
            finally:
                stream.close()
            self.branches = [r for r in ctx.records if r.get("phase") == "repair_resynthesis"]
        for prop in sorted(
            candidates, key=lambda p: Fraction(*p[0].prediction.exact_completion_ratio)
        ):
            if self.compare(*prop):
                break
        return "searched_" + kind


def checks(bundle):
    states = {key: v.status.value for key, v in bundle.checks.items()}
    require(
        bundle.can_execute and len(states) == 8 and set(states.values()) == {"valid"}, str(states)
    )
    return states


def run(job, dest, node):
    start = time.monotonic()
    case_name, strategy, b, k, w, k2, w2, mode = job.split("_")
    b, k, w, k2, w2 = map(int, [b, k, w, k2, w2])
    c = CASES[case_name]
    require(
        w in WIDTHS and w2 in WIDTHS and mode in ("local", "partition", "refinement"), "bad job"
    )
    docs = config(c, b, strategy, k, k2)
    with tempfile.TemporaryDirectory(prefix="pair-") as td:
        root = Path(td)
        paths = {key: root / "input" / (key + ".json") for key in docs}
        for key, doc in docs.items():
            write(paths[key], doc)
        inputs = load_request(paths)
        ctx = RunContext.create(root, "pair", "trial", input_files=paths)
        f = Search(inputs, ctx)
        f.mode = mode
        f.seed_width = w
        f.target_width = w2
        f.new_size = docs["sketch"]["hyperparameters"]["slice_size_bytes"] * k // k2
        result = f.run()
        final = finalize_run(ctx, result)
        require(
            result.contract_met and final.complete and hasattr(f, "initial"),
            f"{result.stop_reason} {str(result.optional_failures)[:200]}",
        )
        meta = dict(
            job=job,
            node=node,
            case=case_name,
            vericcl=PIN,
            buffer_mib=b,
            strategy=strategy,
            stop=result.stop_reason,
            failures=list(result.optional_failures),
            branches=getattr(f, "branches", []),
            model=f.model.version,
            generator=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            candidate_count=len(f.candidates),
        )
        files = {}
        for side, (bundle, bound, record) in (
            ("initial", f.initial),
            ("final", (f.best, f.best_inputs, f.best_record)),
        ):
            raw = ctx.artifact(record["xml"]).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            require(
                digest == bundle.xml_sha256 == record["xml_sha256"]
                and raw == bundle.xml_text.encode(),
                "digest",
            )
            require(bundle.program.channels in WIDTHS, "channels")
            files[side + ".xml"] = raw
            meta[side] = dict(
                xml=digest,
                origin=record["origin"],
                channels=bundle.program.channels,
                chunks=bundle.program.chunks_per_loop,
                checks=checks(bundle),
                slice_bytes=bound.hyperparameters.slice_size_bytes,
                t_us=bundle.prediction.t_pred_us,
            )
        changed = meta["initial"]["xml"] != meta["final"]["xml"]
        if changed:
            require(
                meta["final"]["origin"] not in ("initial", "initial_correctness_repair")
                and Fraction(*f.best.prediction.exact_completion_ratio)
                < Fraction(*f.initial[0].prediction.exact_completion_ratio),
                "unadopted change",
            )
        meta["changed"] = changed
        meta["seconds"] = round(time.monotonic() - start, 3)
        files["pair.json"] = json.dumps(meta, sort_keys=True).encode()
        dest.mkdir(parents=True, exist_ok=True)
        tmp = dest / (job + ".part")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for name, data in files.items():
                z.writestr(name, data)
        tmp.replace(dest / (job + ".zip"))
        print(
            job,
            meta["seconds"],
            result.stop_reason,
            meta["candidate_count"],
            changed,
            round(meta["initial"]["t_us"] / meta["final"]["t_us"], 4),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("--node", default=socket.gethostname())
    parser.add_argument("--dest", type=Path, default=Path("out"))
    a = parser.parse_args()
    run(a.job, a.dest, a.node)

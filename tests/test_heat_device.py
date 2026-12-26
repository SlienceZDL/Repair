"""Offline fixtures for the gpu3 plotting gate. No GPU, clock or bandwidth results."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from repair import binding, grid, nic_plot, plot
from repair.nic_catalog import catalog, xml
from repair.plan import CASES, M, read, sha, write
from repair.selection import SIDES


def observation(events, c, label, i, digest, duration):
    token = f"{i + (10 if label == 'final' else 1):032x}"
    path = events / "examples/heat/output" / ("r" + token[-14:])
    ranks = list(range(c.ranks))
    bounds = [duration - 1, duration + 1]
    write(
        path / "jobs" / ("trace-" + token) / "plan.json",
        dict(
            capture_id=token,
            rank_ids=ranks,
            warmup_iterations=3,
            timed_iterations=1,
            xml_sha256=digest,
        ),
    )
    write(
        path / "reports" / ("trace-" + token + ".json"),
        dict(
            status="complete",
            global_complete=True,
            evidence_kind=grid.SOURCE,
            aligned_ranks=ranks,
            global_span_us=bounds,
            device_durations_us={str(k): duration for k in ranks},
        ),
    )
    return dict(
        uuid=digest,
        capture=token,
        path=str(path),
        span_bounds_us=bounds,
        repeat=i,
        end_us=duration,
        evidence_kind=grid.SOURCE,
        max_clock_error_us=0.5,
        uncertain_inter=0,
        binding_sha=sha(events / "binding.json"),
    )


class TraceTests(unittest.TestCase):
    def test_compatibility_output_is_isolated_by_policy(self):
        c = CASES["ag-2x8-64"]
        folder = Path("runs/nic-example")
        for policy in ("fastest", "strict", "first"):
            exp = Mock(folder=folder, results=folder / policy)
            exp.select.return_value = {c.name: {"pair_id": "test"}}
            exp.measured.return_value = ({}, {})
            out = exp.results / "热图/2x8-AG.csv"
            with (
                patch.object(nic_plot, "draw", return_value=out),
                patch.object(plot, "compatible_csv") as copy,
                patch("builtins.print"),
            ):
                nic_plot.draw_groups(exp, [c.group], compat17=True)
            copy.assert_called_once_with(out, exp.results / "热图-兼容17列")

    def test_endpoint_validation(self):
        expected = {("op", i): (1, 8, 3, M) for i in range(2)}
        items = [
            dict(
                op="op",
                src=1,
                dst=8,
                channel=3,
                bytes=M,
                ready=0,
                start=1,
                send_end=2,
                recv_end=3,
                end=3,
                **{"pass": i},
            )
            for i in range(2)
        ]
        record = dict(events=items, evidence_kind=grid.SOURCE, end_us=4)
        grid.check_transfers(record, expected)
        for field, wrong in {
            "channel": 1,
            "src": 0,
            "pass": 1,
            "end": 2,
            "bytes": M // 2,
            "segments": [[1, 3, M / 2]],
        }.items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                grid.check_transfers(
                    dict(record, events=[{**items[0], field: wrong}, items[1]]), expected
                )
        with self.assertRaises(ValueError):
            grid.check_transfers(dict(record, events=items[:1]), expected)

    def test_verified_plot_and_native_receipts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            c = CASES["ag-2x8-64"]
            events = root / "events" / c.name
            a, b = next(
                k.split("|")
                for k in catalog()["pairs"]
                if k.startswith("vericcl-ag-2x8-")
                and all(xml(n, c, 1)[1]["passes"] > 1 for n in k.split("|"))
            )
            pair = dict(initial=a, final=b, buf=1, xml={}, geometry={})
            for side in SIDES:
                raw, geom = xml(pair[side], c, 1)
                p = root / (side + ".xml")
                p.write_bytes(raw)
                pair["geometry"][side] = geom
                pair["xml"][side] = sha(p)
            identity = dict(case=c.name, size_bytes=64 * M, buffer_bytes=M, xml=pair["xml"])
            csv = root / "热图/2x8-AG.csv"
            frozen = identity
            write(events / "binding.json", frozen)
            series = {}
            for side in SIDES:
                moves = nic_plot.expected(c, pair, side)
                self.assertGreater(pair["geometry"][side]["passes"], 1)
                physical = [
                    dict(
                        op=k,
                        src=u,
                        dst=v,
                        channel=ch,
                        bytes=n,
                        ready=0,
                        start=1,
                        send_end=2,
                        recv_end=3,
                        end=2 if u // 8 == v // 8 else 3,
                        **{"pass": j},
                    )
                    for (k, j), (u, v, ch, n) in moves.items()
                ]
                for i, dt in enumerate((6, 5, 7, 9, 3)):
                    item = observation(events, c, side, i, pair["xml"][side], dt)
                    item["events"] = physical
                    if i == 0:
                        series["measured_" + side] = item.copy()
                    item["native_receipt"] = grid.verify_receipt(events, c, item)
                    write(events / f"{side}-{i}.json", item)
            info = grid.grid(csv, c, series)
            expected_sha = sha(csv)
            summary = binding.captures(events, frozen)
            self.assertEqual(summary["initial"]["chosen"], 0)
            write(
                events / "audit.json",
                dict(**info, binding=frozen, captures=summary, csv_sha=sha(csv)),
            )

            def render(p, fonts, expected_sha=expected_sha):
                self.assertEqual(sha(p), expected_sha)
                p.with_suffix(".pdf").write_bytes(b"fixture")

            with patch.object(plot, "render", side_effect=render):
                nic_plot.draw(root, c, pair, identity)
            bad = read(events / "initial-4.json")
            receipt = Path(bad["path"]) / "reports" / ("trace-" + bad["capture"] + ".json")
            write(receipt, dict(read(receipt), evidence_kind="simulated"))
            with self.assertRaisesRegex(ValueError, "incomplete native"):
                nic_plot.inspect(root, c, pair, identity)

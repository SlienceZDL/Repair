"""Validate shipped input and keep historical examples separate from live results."""

import csv
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from repair import bench, plot, targets
from repair.plan import CASES, SIZES, M, write

ROOT = targets.BUNDLED.parent


class ReferenceFiles(unittest.TestCase):
    def test_source_bytes(self):
        lines = (ROOT / "SHA256SUMS").read_text().splitlines()
        names = ["A100-Algbw.md", "修复/修复前后algbw.csv"]
        names += [f"热图/2x8-{op}.{ext}" for op in ("AG", "AR") for ext in ("csv", "pdf")]
        names.append("rail-structure.csv")
        self.assertEqual(len(lines), len(names))
        for line, name in zip(lines, names, strict=True):
            self.assertEqual(
                line, hashlib.sha256((ROOT / name).read_bytes()).hexdigest() + "  " + name
            )

    def test_automatic_reference_and_optional_legacy_file(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(targets, "REFERENCE", Path(tmp) / "a100-reference.json"),
        ):
            expected = targets.load()
            self.assertEqual(set(expected), set(CASES))
            self.assertFalse(targets.REFERENCE.exists())
            write(targets.REFERENCE, expected)
            self.assertEqual(targets.load(), expected)
            write(targets.REFERENCE, {**expected, "ag-2x8-4": "0.01"})
            with self.assertRaisesRegex(ValueError, "installed reference differs"):
                targets.load()

    def test_historical_examples(self):
        with (ROOT / "修复" / "修复前后algbw.csv").open(newline="") as source:
            data = list(csv.reader(source))
        self.assertEqual(data[0], bench.HEADER)
        self.assertEqual(
            [row[:2] for row in data[1:]],
            [[group, str(size * M)] for group in ("ag-2x8", "ar-2x8") for size in SIZES],
        )
        for op in ("AG", "AR"):
            src = ROOT / "热图" / f"2x8-{op}.csv"
            links, cut, *_ = plot.load(src, historical=True)
            self.assertEqual((len(links), cut), (80, 64))
            with self.assertRaisesRegex(ValueError, "protect reference PDFs"):
                plot.render(src)

"""Local provenance checks using only synthetic metadata."""

import hashlib
import unittest
from pathlib import Path

from runnerwpt import __version__
from verify_run import check, read_object


class VerificationTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        files = [root / "run.py", *sorted((root / "runnerwpt").glob("*.py"))]
        self.record = {
            "version": __version__,
            "code_hashes": {
                str(p.relative_to(root)).replace("/", "\\"): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files
            },
            "config": read_object(root / "study.json"),
        }

    def test_windows_paths_and_edl(self):
        self.assertEqual(check(self.record), [])
        self.assertEqual(self.record["config"]["muscle_names"][2], "Extensor digitorum longus")
        self.assertEqual(self.record["config"]["plot_labels"][2], "EDL")

    def test_detect_source_and_setting_changes(self):
        self.record["code_hashes"]["run.py"] = "0" * 64
        self.record["config"]["seed"] += 1
        messages = " ".join(check(self.record))
        self.assertIn("run.py", messages)
        self.assertIn("seed", messages)

    def test_missing_metadata_or_extra_paths(self):
        with self.assertRaises(ValueError):
            check({})
        self.record["code_hashes"]["../outside"] = ""
        self.assertTrue(check(self.record))

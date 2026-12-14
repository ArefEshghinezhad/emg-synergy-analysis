"""Small end-to-end tests using only deterministic synthetic waveforms."""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from runnerwpt.analysis import process
from runnerwpt.data import Cycle
from runnerwpt.report import report
from runnerwpt.sensitivity import omission_diagnostics
from runnerwpt.settings import BANDS, CONDITIONS, Config
from runnerwpt.statistics import effect_rows
from start import build_args


def synthetic():
    """Distinct sample lengths, including unequal counts in one pair."""
    data = {}
    rng = np.random.default_rng(55)
    for rid in ("R01", "R02"):
        for cond in CONDITIONS:
            trials = []
            count = 3 if (rid, cond) == ("R02", "Post") else 2
            for j in range(count):
                n = 670 + 19 * j
                t = np.linspace(0.0, 1.0, n)
                centers = np.array([0.18, 0.18, 0.42, 0.42, 0.62, 0.62, 0.8, 0.8])
                envelope = 0.07 + np.exp(-(((t[:, None] - centers) / 0.11) ** 2))
                x = rng.normal(size=(n, 8)) * envelope
                trials.append(Cycle(f"Cycle{j + 1}", x, 190 + j))
            data[rid, cond] = trials
    return data


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.out = Path(cls.tmp.name)
        cls.data = synthetic()
        cls.cfg = Config(
            starts=3,
            tolerance=5e-4,
            bootstraps=100,
            jackknife_starts=2,
            expected_runners=2,
            common_k=3,
        )
        with threadpool_limits(1), redirect_stdout(io.StringIO()):
            cls.result = process(cls.data, cls.cfg, cls.out)

    def test_runner_level_n_and_direct_contrasts(self):
        rows = self.result.rows
        self.assertEqual(len(rows["primary_k90"]), 4)
        self.assertTrue(
            all(
                d["n_pairs"] == 2
                for d in rows["primary_k90"] + rows["secondary_scalars"] + rows["secondary_profiles"]
            )
        )
        self.assertEqual(len(rows["model_order"]), 20)
        self.assertEqual(len(rows["paired_k90"]), 10)
        self.assertEqual(len(rows["activation_C"]), 20 * 101)
        self.assertEqual(len(rows["secondary_profiles"]), 5 * 3 * 101)
        ranked = {(r["id"], r["band"]): r["Post_minus_Pre"] for r in rows["paired_k90"]}
        contrasts = [r for r in rows["paired_secondary"] if r["metric"] == "k90_band_contrast"]
        self.assertEqual(len(contrasts), 2 * 6)
        for r in contrasts:
            a, b = r["band"].split("-")
            self.assertEqual(r["Post_minus_Pre"], ranked[r["id"], a] - ranked[r["id"], b])
        self.assertTrue(
            all(
                r["p_max"] >= r["p_unadjusted"]
                for r in rows["secondary_scalars"] + rows["secondary_profiles"]
            )
        )
        self.assertTrue(any("unequal" in v for v in self.result.quality))

    def test_record_archive_matches_both_fits(self):
        rows = self.result.rows
        orders = {(r["id"], r["condition"], r["band"]): r for r in rows["model_order"]}
        with (self.out / "array_index.csv").open(encoding="utf-8-sig") as csvf:
            for line in csv.DictReader(csvf):
                rec = (line["id"], line["condition"])
                with np.load(self.out / line["file"], allow_pickle=False) as ar:
                    self.assertEqual(len(ar["cycle_names"]), len(self.data[rec]))
                    np.testing.assert_allclose(ar["divisor"], self.result.scales[rec[0]])
                    for j, b in enumerate(BANDS):
                        obs = ar["normalized_rms"][:, j]
                        for tag, field in [("", "vaf_common"), ("_individual", "vaf_at_k90")]:
                            w = ar[b + tag + "_W"]
                            c = ar[b + tag + "_C"]
                            np.testing.assert_allclose(np.linalg.norm(w, axis=0), 1.0)
                            pred = c @ w.T
                            vaf = 100 * (1 - np.sum((obs - pred) ** 2) / np.sum(obs**2))
                            self.assertAlmostEqual(vaf, orders[(*rec, b)][field], places=9)
                        ci = self.result.ids.index(rec[0])
                        cj = self.result.conditions.index(rec[1])
                        np.testing.assert_allclose(
                            ar[b + "_C"].mean(0), self.result.aligned[b].C[ci, cj]
                        )

    def test_events_and_diagnostics_use_expected_denominators(self):
        rows = self.result.rows
        self.assertEqual(len(rows["cycle_omission"]), 9 * 5)
        self.assertEqual(len(rows["event_C"]), 9 * 5 * 3)
        self.assertEqual(len(rows["event_record_C"]), 4 * 5 * 3)
        self.assertTrue(all(r["paired_components"] == 6 for r in rows["stability_summary"]))
        self.assertTrue(all(r["n_records"] == 4 for r in rows["stability_summary"]))
        r = next(r for r in rows["event_record_C"] if r["id"] == "R02" and r["condition"] == "Post")
        self.assertEqual(r["n_cycles"], 3)

    def test_sensitivity_keeps_single_omissions_separate(self):
        with threadpool_limits(1):
            rows = omission_diagnostics(self.result, self.cfg, None)
        self.assertEqual(len(rows), 45)
        self.assertTrue(all(r["change"] == r["k90_retained"] - r["k90_full"] for r in rows))

    def test_one_record_cannot_produce_inference(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            threadpool_limits(1),
            redirect_stdout(io.StringIO()),
        ):
            with patch("runnerwpt.analysis.common_rank", return_value=None):
                solo = process({("R01", "Post"): self.data["R01", "Post"]}, self.cfg, Path(tmp))
            self.assertFalse(solo.aligned)
            self.assertNotIn("primary_k90", solo.rows)
            self.assertNotIn("secondary_scalars", solo.rows)
            self.assertNotIn("weights_W", solo.rows)
            self.assertEqual(len(solo.rows["model_order"]), 5)

    def test_report_without_figures(self):
        audit = [
            {"status": "included", "samples": len(c.x)} for seq in self.data.values() for c in seq
        ]
        report(
            self.result,
            self.out,
            self.cfg,
            dict(version="test", excluded_cycles=0, events_requested=True),
            audit,
        )
        html = (self.out / "report.html").read_text(encoding="utf-8")
        self.assertIn("primary_k90.csv", html)
        self.assertIn("event_record_C.csv", html)
        self.assertIn("B4-B1", html)
        self.assertNotIn('src="http', html)

    def test_launcher_flags(self):
        sample = build_args("1", Path("my folder") / "Post.xlsx")
        self.assertIn("--sensitivity", sample)
        self.assertEqual(sample[sample.index("--condition") + 1], "Post")
        self.assertEqual(build_args("2", Path("Data"))[0], "check")
        self.assertNotIn("--sensitivity", build_args("3", Path("Data")))
        self.assertIn("--sensitivity", build_args("4", Path("Data")))
        self.assertIn("Pre", build_args("5", Path("Pre.xlsx")))

    def test_constant_difference_has_no_standardized_effect(self):
        pre = np.zeros((30, 1))
        value = effect_rows(pre, pre + 0.1, self.cfg)[0]
        self.assertTrue(np.isnan(value["dz"]))
        self.assertEqual(value["delta_sd"], 0.0)

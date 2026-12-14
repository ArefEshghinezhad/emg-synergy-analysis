"""Scientific checks. All inputs here are synthetic."""

import unittest
from dataclasses import replace

import numpy as np

from runnerwpt.data import Cycle
from runnerwpt.settings import PHASE, Config
from runnerwpt.signals import (
    extract,
    packet_paths,
    packet_response,
    padded_packets,
    preprocess,
    scale_by_runner,
    welch_features,
)


class SignalTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config().validate()
        self.x = np.random.default_rng(311).normal(size=(1321, 8))

    def test_plan(self):
        self.assertEqual(self.cfg.level, 4)
        self.assertEqual(self.cfg.half_window, 50)
        self.assertEqual(self.cfg.edge_samples, 155)
        self.assertEqual(packet_paths(self.cfg)[:4], ["aaaa", "aaad", "aadd", "aada"])
        self.assertEqual(Config(sampling_hz=1000).validate().level, 3)
        with self.assertRaises(ValueError):
            Config(sampling_hz=1926).validate()
        with self.assertRaises(ValueError):
            Config(wavelet="bior1.3").validate()

    def test_reconstruction_and_total_energy(self):
        for n in (1321, 1312, 1299):
            for wavelet, offset in [("db4", 0), ("db4", 8), ("sym8", 0)]:
                cfg = replace(self.cfg, wavelet=wavelet, packet_offset=offset)
                y = self.x[:n]
                padded, z, sl = padded_packets(y, cfg, all_nodes=True)
                self.assertEqual(padded.shape[0] % 16, 0)
                np.testing.assert_allclose(z.sum(0)[sl], y, atol=2e-10)
                np.testing.assert_allclose((z * z).sum((0, 1)), (padded * padded).sum(0), rtol=2e-11)

    def test_tones_localize_in_frequency_order(self):
        f = np.array([31.25, 93.75, 156.25, 218.75, 281.25])
        y = np.sin(2 * np.pi * np.outer(np.arange(8000) / 2000, f))
        _, z, sl = padded_packets(y, self.cfg, True)
        allocation = np.mean(z[:, sl] ** 2, axis=1) / np.mean(y**2, axis=0)
        theory = packet_response(self.cfg, f)
        np.testing.assert_equal(np.argmax(allocation, axis=0), np.arange(5))
        np.testing.assert_allclose(allocation, theory, atol=0.012)
        np.testing.assert_allclose(theory.sum(0), 1, atol=1.0e-12)
        self.assertGreater(theory[3, 4], 0.1)  # packets are not ideal rectangular filters

    def test_native_rms_exact_at_grid_samples(self):
        x = self.x[:1201]
        feats = extract(Cycle("A", x, 301), self.cfg)
        self.assertEqual(feats.envelope.shape, (5, 101, 8))
        self.assertEqual(feats.toe_pct, 25.0)
        y = x - x.mean(0)
        np.testing.assert_allclose(
            feats.envelope[0, 50], np.sqrt(np.mean(y[550:651] ** 2, axis=0)), rtol=1e-12
        )
        self.assertTrue(np.all(feats.envelope >= 0))
        self.assertEqual(len(PHASE), 101)
        np.testing.assert_allclose(feats.ms[0], np.mean(y * y, axis=0), rtol=1e-12)

    def test_spectral_indices(self):
        z = np.arange(1400) / 2000
        data = np.column_stack([np.sin(2 * np.pi * f * z) for f in (50, 110, 213, 320)])
        _, _, d = welch_features(data, 2000)
        np.testing.assert_allclose(d["MNF_20_450_Hz"], [50, 110, 213, 320], atol=0.05)
        np.testing.assert_allclose(d["MDF_20_450_Hz"], [50, 110, 213, 320], atol=0.05)
        self.assertGreater(d["fraction_20_250_of_20_450_pct"][0], 99.9)
        self.assertLess(d["fraction_20_250_of_20_450_pct"][-1], 0.1)

    def test_filter_only_when_requested(self):
        np.testing.assert_allclose(preprocess(self.x, self.cfg), self.x - self.x.mean(0))
        t = np.arange(5000) / 2000
        v = np.sin(2 * np.pi * t[:, None] * [50.0, 100.0, 700.0])
        q = preprocess(v, Config(notch_hz=50, bandpass_hz=[20.0, 450.0]))
        std = np.std(q[1000:-1000], axis=0)
        self.assertLess(std[0], 0.03)
        self.assertGreater(std[1], 0.6)
        self.assertLess(std[2], 0.04)

    def test_same_reference_within_pair_not_across_people(self):
        d = {("a", "Pre"): 1.0, ("a", "Post"): 3.0, ("b", "Pre"): 10.0, ("b", "Post"): 10.0}
        for method in ("shared_peak", "shared_p95"):
            cfg = replace(self.cfg, normalization=method)
            features = {k: [extract(Cycle("1", self.x * scale), cfg)] for k, scale in d.items()}
            scales, arr = scale_by_runner(features, cfg)
            np.testing.assert_allclose(arr["a", "Post"], arr["a", "Pre"] * 3, rtol=1e-11)
            np.testing.assert_allclose(arr["b", "Post"], arr["b", "Pre"])
            self.assertTrue(np.all(scales["a"] < scales["b"]))
            other, brr = scale_by_runner(dict(reversed(list(features.items()))), cfg)
            for k in scales:
                np.testing.assert_allclose(scales[k], other[k])
            for k in arr:
                np.testing.assert_allclose(arr[k], brr[k])

    def test_short_or_flat_is_rejected(self):
        with self.assertRaises(ValueError):
            extract(Cycle("s", self.x[:200]), self.cfg)
        with self.assertRaises(ValueError):
            extract(Cycle("s", np.zeros_like(self.x)), self.cfg)

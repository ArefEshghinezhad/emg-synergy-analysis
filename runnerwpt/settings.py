"""Protocol constants and reproducible, user-editable settings."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pywt

CHANNELS = ("m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8")
BANDS = ("Full", "B1", "B2", "B3", "B4")
LIMITS = ((None, None), (0.0, 62.5), (62.5, 125.0), (125.0, 187.5), (187.5, 250.0))
BAND_LABELS = dict(zip(BANDS, ["Broadband"] + [f"{a:g}–{b:g} Hz" for a, b in LIMITS[1:]]))
NAMES = (
    "Tibialis anterior",
    "Peroneus longus",
    "Extensors of the ankle",
    "Soleus",
    "Gastrocnemius, medial head",
    "Gastrocnemius, lateral head",
    "Biceps femoris",
    "Vastus lateralis",
)
LABELS = ("TA", "PL", "M3", "SOL", "MG", "LG", "BF", "VL")
PHASE = np.linspace(0, 100, 101)
CONDITIONS = ("Pre", "Post")


@dataclass(frozen=True)
class Config:
    sampling_hz: int = 2000
    input_note: str = "Signed EMG. A prior 20-450 Hz filter is suspected, unconfirmed."
    units: str = "input units"
    muscle_names: list[str] = field(default_factory=lambda: list(NAMES))
    plot_labels: list[str] = field(default_factory=lambda: list(LABELS))
    bandpass_hz: list[float] | None = None
    notch_hz: int | None = None
    wavelet: str = "db4"
    packet_offset: int = 0
    rms_ms: float = 50.0
    normalization: str = "shared_peak"
    starts: int = 20
    max_iter: int = 3000
    tolerance: float = 1e-4
    common_k: int | None = None
    rank_rule: str = "coverage"
    seed: int = 14287
    permutations: int = 19999
    bootstraps: int = 10000
    jackknife_starts: int = 3
    expected_runners: int = 30
    equalize_cycles: bool = False

    @property
    def level(self):
        return int(round(math.log2(self.sampling_hz / 125.0)))

    @property
    def half_window(self):
        return round(self.sampling_hz * self.rms_ms / 2000)

    @property
    def edge_samples(self):
        return (pywt.Wavelet(self.wavelet).dec_len - 1) * (2**self.level - 1) + self.half_window

    def validate(self):
        if type(self.sampling_hz) is not int or self.sampling_hz not in (1000, 2000, 4000, 8000):
            raise ValueError(
                "Use 1000, 2000, 4000 or 8000 Hz for exact nominal 62.5-Hz packets. Do not round the acquisition rate."
            )
        for a in (self.muscle_names, self.plot_labels):
            if (
                not isinstance(a, list)
                or len(a) != 8
                or not all(isinstance(s, str) and s.strip() for s in a)
                or len(set(a)) != 8
            ):
                raise ValueError(
                    "Specify eight distinct names and eight distinct plot labels in m1 through m8 order."
                )
        if not all(isinstance(s, str) and s.strip() for s in [self.units, self.input_note]):
            raise ValueError("Specify the input units or 'input units', and supply the input note.")
        if self.bandpass_hz is not None:
            if len(self.bandpass_hz) != 2 or not (
                0 < self.bandpass_hz[0] < 62.5 and 250 <= self.bandpass_hz[1] < self.sampling_hz / 2
            ):
                raise ValueError(
                    "Band-pass must cover the target packets. Use 0 < low < 62.5 and 250 <= high < Nyquist."
                )
        if self.notch_hz not in (None, 50, 60):
            raise ValueError("notch_hz must be null, 50 or 60.")
        if type(self.packet_offset) is not int or not 0 <= self.packet_offset < 2**self.level:
            raise ValueError("packet_offset must be an integer between zero and 2^J - 1.")
        if not pywt.Wavelet(self.wavelet).orthogonal:
            raise ValueError("Choose a discrete orthogonal wavelet.")
        if not 5 <= self.rms_ms <= 200:
            raise ValueError("rms_ms must be between 5 and 200.")
        if self.normalization not in ("shared_peak", "shared_p95"):
            raise ValueError("Choose shared_peak or shared_p95.")
        for name in (
            "starts",
            "max_iter",
            "seed",
            "permutations",
            "bootstraps",
            "jackknife_starts",
            "expected_runners",
        ):
            v = getattr(self, name)
            if type(v) is not int or v < (0 if name in ("seed", "jackknife_starts") else 1):
                raise ValueError(f"Invalid integer setting {name}.")
        if not 0 < self.tolerance < 0.1 or self.max_iter < 10:
            raise ValueError("Invalid convergence settings.")
        if self.rank_rule not in ("coverage", "mode"):
            raise ValueError("Choose coverage or mode for rank_rule.")
        if self.common_k is not None and (
            type(self.common_k) is not int or not 1 <= self.common_k <= 7
        ):
            raise ValueError("common_k must be null or a rank from 1 to 7.")
        if type(self.equalize_cycles) is not bool:
            raise ValueError("equalize_cycles must be true or false.")
        return self

    @classmethod
    def read(cls, path, overrides=None):
        kwargs = json.loads(Path(path).read_text(encoding="utf-8-sig")) if path else {}
        if not isinstance(kwargs, dict):
            raise ValueError("Settings must be a JSON object.")
        unknown = set(kwargs).difference(asdict(cls()))
        if unknown:
            raise ValueError(f"Unrecognized settings: {sorted(unknown)}")
        kwargs.update(overrides or {})
        return cls(**kwargs).validate()

"""Physical-time processing of each signed EMG cycle, before time normalization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pywt
from scipy import signal
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.ndimage import uniform_filter1d

from .settings import BANDS, PHASE


@dataclass
class Features:
    sheet: str
    toe_pct: float | None
    envelope: np.ndarray  # representation x 101 points x eight channels
    channel_peak: np.ndarray  # broadband RMS, physical samples
    ms: np.ndarray  # mean square of signed reconstructions, input units squared
    spectra: dict
    f: np.ndarray
    psd: np.ndarray
    original_n: int


def preprocess(x, cfg):
    """No rectification or phase warping before the WPT."""
    y = np.asarray(x, dtype=float) - np.mean(x, axis=0)
    if cfg.notch_hz:
        b, a = signal.iirnotch(cfg.notch_hz, 30, fs=cfg.sampling_hz)
        y = signal.sosfiltfilt(signal.tf2sos(b, a), y, axis=0)
    if cfg.bandpass_hz:
        # N=2 prototype -> 4th-order bandpass per pass, applied forward and back.
        sos = signal.butter(2, cfg.bandpass_hz, btype="bandpass", fs=cfg.sampling_hz, output="sos")
        y = signal.sosfiltfilt(sos, y, axis=0)
    if not np.isfinite(y).all() or np.any(y.std(0) <= np.finfo(float).tiny):
        raise ValueError("Zero or non-finite signals after filtering.")
    return y


def packet_paths(cfg):
    v = pywt.WaveletPacket(
        np.zeros(2**cfg.level), cfg.wavelet, mode="periodization", maxlevel=cfg.level
    )
    return [node.path for node in v.get_level(cfg.level, order="freq")]


def padded_packets(y, cfg, all_nodes=False):
    """Orthogonal decimated WPT. Reflect outside each cycle, pad to a multiple
    of 2**J, reconstruct each requested leaf at the original sampling rate.
    The retained interval is separated from the periodic seam by a guard.
    """
    g = cfg.edge_samples
    q = 2**cfg.level
    left = g + cfg.packet_offset
    extra = (-(len(y) + left + g)) % q
    padded = np.pad(y, ((left, g + extra), (0, 0)), mode="reflect")
    wp = pywt.WaveletPacket(padded, cfg.wavelet, mode="periodization", maxlevel=cfg.level, axis=0)
    freq = wp.get_level(cfg.level, order="freq")
    recon = []
    for node in freq if all_nodes else freq[:4]:
        v = pywt.WaveletPacket(None, cfg.wavelet, mode="periodization", maxlevel=cfg.level, axis=0)
        v[node.path] = node.data
        z = v.reconstruct(update=False)
        if z.shape != padded.shape:
            raise RuntimeError("Packet reconstruction length mismatch.")
        recon.append(z)
    return padded, np.stack(recon), slice(left, left + len(y))


def packet_response(cfg, freqs):
    """Analysis-filter energy partition on the original Hz axis (phase average).
    This describes the orthogonal filter bank alone, not the input spectrum.
    """
    w = pywt.Wavelet(cfg.wavelet)
    omega = 2 * np.pi * np.asarray(freqs, float) / cfg.sampling_hz
    filters = {"a": w.dec_lo, "d": w.dec_hi}
    gain = {
        (i, ch): abs(signal.freqz(h, worN=(2**i) * omega)[1]) ** 2 / 2
        for i in range(cfg.level)
        for ch, h in filters.items()
    }
    return np.stack(
        [np.prod([gain[j, ch] for j, ch in enumerate(path)], axis=0) for path in packet_paths(cfg)]
    )


def welch_features(y, fs):
    # Hann 250 ms, 50% overlap, zero-padded to a 1-Hz computational grid.
    # The independent frequency resolution is not 1 Hz.
    count = min(len(y), round(fs / 4))
    f, p = signal.welch(
        y,
        fs=fs,
        window="hann",
        nperseg=count,
        noverlap=count // 2,
        nfft=int(fs),
        detrend="constant",
        scaling="density",
        axis=0,
    )

    def power(lo, hi):
        b = (f >= lo) & (f <= hi)
        return trapezoid(p[b], x=f[b], axis=0)

    mask = (f >= 20) & (f <= 450)
    xx, pp = f[mask], p[mask]
    integral = cumulative_trapezoid(pp, x=xx, axis=0, initial=0)
    total = integral[-1]
    if np.any(total <= 0):
        raise ValueError("No measurable power in 20–450 Hz.")
    mean = trapezoid(pp * xx[:, None], x=xx, axis=0) / total
    median = np.array([np.interp(v / 2, col, xx) for v, col in zip(total, integral.T)])
    overall = power(0, fs / 2)

    def line(h):
        center = power(h - 2, h + 2)
        adjacent = 0.5 * (power(h - 12, h - 8) + power(h + 8, h + 12))
        eps = np.finfo(float).tiny
        return 10 * (np.log10(np.maximum(center, eps)) - np.log10(np.maximum(adjacent, eps)))

    return (
        f,
        p,
        dict(
            MNF_20_450_Hz=mean,
            MDF_20_450_Hz=median,
            fraction_20_250_of_20_450_pct=100 * power(20, 250) / total,
            fraction_below20_pct=100 * power(0, 20) / overall,
            fraction_above450_pct=100 * power(450, fs / 2) / overall,
            line50_contrast_dB=line(50),
            line60_contrast_dB=line(60),
        ),
    )


def extract(cyc, cfg):
    y = preprocess(cyc.x, cfg)
    if len(y) <= 2 * cfg.edge_samples + 2:
        raise ValueError("Short cycle for WPT and moving RMS.")
    full, packets, center = padded_packets(y, cfg)
    signals = np.concatenate([full[None, :, :], packets])
    squared = signals**2
    ms = squared[:, center].mean(axis=1)
    # Each odd, centered window covers +/- half_window physical samples.
    smooth = uniform_filter1d(squared, size=2 * cfg.half_window + 1, axis=1, mode="reflect")
    rms = np.sqrt(np.maximum(smooth[:, center], 0))
    peak = rms[0].max(axis=0)
    grid = np.linspace(0.0, 100.0, len(y))
    env = np.stack([np.column_stack([np.interp(PHASE, grid, v) for v in x.T]) for x in rms])
    if (
        env.shape != (len(BANDS), len(PHASE), 8)
        or not np.isfinite(env).all()
        or np.any(np.linalg.norm(env, axis=1) == 0)
    ):
        raise ValueError(f"Missing or invalid RMS channel in {cyc.sheet}.")
    f, psd, metrics = welch_features(y, cfg.sampling_hz)
    toe_pct = None if cyc.toe_off is None else 100 * (cyc.toe_off - 1) / (len(y) - 1)
    return Features(cyc.sheet, toe_pct, env, peak, ms, metrics, f, psd, len(y))


def scale_by_runner(features, cfg):
    """One positive divisor per runner x muscle. Do not scale bands separately."""
    scales = {}
    for rid in dict.fromkeys(key[0] for key in features):
        all_cycles = [
            trial for (person, _), trials in features.items() if person == rid for trial in trials
        ]
        if cfg.normalization == "shared_peak":
            d = np.max(np.stack([u.channel_peak for u in all_cycles]), axis=0)
        else:
            d = np.percentile(np.concatenate([u.envelope[0] for u in all_cycles], axis=0), 95, axis=0)
        if not np.isfinite(d).all() or np.any(d <= 0):
            raise ValueError(f"Nonpositive normalization factor in {rid}.")
        scales[rid] = d
    arrays = {
        key: np.stack([trial.envelope for trial in seq]) / scales[key[0]]
        for key, seq in features.items()
    }
    return scales, arrays

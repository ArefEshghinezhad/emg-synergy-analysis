"""Predefined one-at-a-time sensitivity runs. No statistical selection of settings."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from .analysis import run_map
from .data import table
from .factors import fit
from .settings import BANDS
from .signals import extract, scale_by_runner


def variants(cfg):
    options = [
        ("filter_20_450", dict(bandpass_hz=[20.0, 450.0])),
        ("filter_20_400", dict(bandpass_hz=[20.0, 400.0])),
        ("RMS_30", dict(rms_ms=30.0)),
        ("RMS_70", dict(rms_ms=70.0)),
        ("pooled_p95", dict(normalization="shared_p95")),
        ("wavelet_sym8", dict(wavelet="sym8")),
        ("notch_50", dict(notch_hz=50)),
        (
            "offset_half",
            dict(packet_offset=(cfg.packet_offset + 2 ** (cfg.level - 1)) % (2**cfg.level)),
        ),
    ]
    for label, change in options:
        alt = replace(cfg, **change).validate()
        if alt != cfg:
            yield label, alt


def _k90(item, cfg):
    key, x = item
    with threadpool_limits(limits=1):
        for k in range(1, 9):
            model = fit(x, k, cfg)
            if model.vaf >= 90:
                return key, k, model.vaf, model.local.min()
    raise ValueError("Cannot reach 90% VAF.")


def omission_diagnostics(res, cfg, pool):
    """Re-evaluate individual k90 from the remaining cycles at fixed reference.
    The full rank search start schedule is used, independent of jackknife_starts.
    No excluded cycle is used for training. The original scalar divisors are held fixed.
    """

    def tasks():
        for rec, a in res.arrays.items():
            if len(a) < 2:
                continue
            for j, b in enumerate(BANDS):
                for i, cyc in enumerate(res.features[rec]):
                    yield ((*rec, b, cyc.sheet), np.delete(a[:, j], i, axis=0))

    table_rows = []
    for (rid, cond, b, sheet), k, v, local in run_map(pool, _k90, tasks(), cfg):
        base = res.choices[rid, cond, b]["k90"]
        table_rows.append(
            dict(
                id=rid,
                condition=cond,
                band=b,
                omitted_sheet=sheet,
                k90_full=base,
                k90_retained=k,
                change=k - base,
                vaf_retained=v,
                min_local_retained=local,
            )
        )
    return table_rows


def run(data, res, cfg, out, jobs):
    n = len(res.ids)
    rows, summary = [], []
    failed = []

    def collate(variant, values):
        ks = {}
        for (rid, cond, b), k, v, loc in values:
            ks[rid, cond, b] = k
            rows.append(
                dict(
                    variant=variant,
                    id=rid,
                    condition=cond,
                    band=b,
                    k90=k,
                    vaf_at_k90=v,
                    min_local_at_k90=loc,
                )
            )
        for b in BANDS:
            counts = np.array([[ks[r, c, b] for c in res.conditions] for r in res.ids])
            metrics = {f"{c}_mean": counts[:, i].mean() for i, c in enumerate(res.conditions)}
            if counts.shape[1] == 2:
                metrics["mean_Post_minus_Pre"] = np.mean(counts[:, 1] - counts[:, 0])
            summary.append(dict(variant=variant, band=b, n_runners=n, **metrics))
        table(out / "sensitivity_k90.csv", rows)
        table(out / "sensitivity_summary.csv", summary)

    collate(
        "base",
        [
            ((r["id"], r["condition"], r["band"]), r["k90"], r["vaf_at_k90"], r["min_local_at_k90"])
            for r in res.rows["model_order"]
        ],
    )
    with ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else nullcontext(None) as pool:
        for name, alt in variants(cfg):
            print(f"Checking sensitivity: {name} ...", flush=True)
            try:
                feats = {r: [extract(cyc, alt) for cyc in seq] for r, seq in data.items()}
                _, arrays = scale_by_runner(feats, alt)
                tasks = [
                    ((*key, b), a[:, j]) for key, a in arrays.items() for j, b in enumerate(BANDS)
                ]
                values = list(run_map(pool, _k90, tasks, alt))
                collate(name, values)
            except ValueError as exc:
                failed.append(f"{name}: {exc}")
        try:
            print("Checking k90 after omitting each cycle in turn ...", flush=True)
            omissions = omission_diagnostics(res, cfg, pool)
            if omissions:
                res.rows["sensitivity_omissions"] = omissions
                table(out / "sensitivity_omissions.csv", omissions)
        except ValueError as exc:
            failed.append(f"omission_k90: {exc}")
    if failed:
        res.quality.extend(failed)
        (out / "sensitivity_errors.txt").write_text("\n".join(failed), encoding="utf-8")
    res.rows["sensitivity_summary"] = summary
    return failed

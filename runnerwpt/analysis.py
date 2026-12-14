"""Pipeline for single-recording verification and a paired dominant-leg cohort."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import repeat

import numpy as np
from threadpoolctl import threadpool_limits

from .alignment import align, phase_summary, temporal
from .data import table
from .factors import common_rank, cycle_stability, ranks, rule
from .settings import BAND_LABELS, BANDS, CHANNELS, LIMITS, PHASE
from .signals import extract, packet_paths, packet_response, scale_by_runner
from .statistics import primary, secondary


def describe_signals(data, cfg, rows):
    paths = packet_paths(cfg)
    rows["channels"] = [
        dict(channel=m, label=a, reported_name=b)
        for m, a, b in zip(CHANNELS, cfg.plot_labels, cfg.muscle_names)
    ]
    for j, (b, (lo, hi)) in enumerate(zip(BANDS, LIMITS)):
        rows["representations"].append(
            dict(
                band=b,
                label=BAND_LABELS[b],
                nominal_low_Hz=lo,
                nominal_high_Hz=hi,
                packet=paths[j - 1] if j else "all_input",
                level=cfg.level if j else "",
            )
        )
    hz = np.arange(0, cfg.sampling_hz / 2 + 0.125, 0.25)
    response = packet_response(cfg, hz)
    if not np.allclose(response.sum(axis=0), 1, atol=1e-8, rtol=0):
        raise ValueError("The wavelet filter bank is not energy conserving.")
    for f, s in zip(hz, response.T):
        rows["packet_response"].append(
            dict(Hz=f, **{b: v for b, v in zip(BANDS[1:], s[:4])}, remaining=s[4:].sum())
        )
    features = {key: [extract(c, cfg) for c in seq] for key, seq in data.items()}
    scales, arrays = scale_by_runner(features, cfg)
    for rid, factors in scales.items():
        for j, m in enumerate(CHANNELS):
            rows["amplitude_reference"].append(
                dict(
                    id=rid,
                    channel=m,
                    divisor=factors[j],
                    units=cfg.units,
                    method=cfg.normalization,
                    scope="Pre+Post" if len(features) > len(scales) else "single_file",
                )
            )
    for (rid, cond), trials in features.items():
        for j, m in enumerate(CHANNELS):
            series = []
            for t in trials:
                metrics = {key: v[j] for key, v in t.spectra.items()}
                metrics.update({f"{b}_mean_square": t.ms[i, j] for i, b in enumerate(BANDS)})
                row = dict(id=rid, condition=cond, sheet=t.sheet, channel=m, **metrics)
                rows["spectra_cycle"].append(row)
                series.append(metrics)
            rows["spectra_record"].append(
                dict(
                    id=rid,
                    condition=cond,
                    channel=m,
                    n_cycles=len(trials),
                    **{key: np.mean([v[key] for v in series]) for key in series[0]},
                )
            )
    return features, scales, arrays


def _curve(item, cfg):
    key, x = item
    with threadpool_limits(limits=1):
        try:
            return key, ranks(x, cfg)
        except ValueError as e:
            raise ValueError(f"Model {key}: {e}") from e


def _omit(item, cfg):
    key, x, reference = item
    with threadpool_limits(limits=1):
        return key, cycle_stability(x, reference, cfg)


def run_map(pool, fn, items, cfg):
    if pool is None:
        return map(fn, items, repeat(cfg))
    return pool.map(fn, items, repeat(cfg), chunksize=1)


@dataclass
class Result:
    rows: dict
    ids: list
    conditions: tuple
    features: dict
    arrays: dict
    scales: dict
    rank_by_band: dict
    aligned: dict
    choices: dict
    quality: list


def collect_ranks(job, curve, rows, quality):
    rid, cond, band = job
    choice, gains = rule(curve)
    key = dict(id=rid, condition=cond, band=band)
    for k, f in curve.items():
        rows["vaf_curve"].append(
            dict(
                **key,
                k=k,
                method=f.method,
                vaf_pct=f.vaf,
                min_local_pct=f.local.min(),
                gain_next_pp=gains[k],
                selected_90=(k == choice["k90"]),
                rmse=f.rmse,
                starts=f.starts,
                converged_valid=f.success,
                iteration_limit=f.limit,
                best_iterations=f.iterations,
                best_seed=f.seed_best,
                **{f"{m}_vaf_pct": v for m, v in zip(CHANNELS, f.local)},
            )
        )
    if choice["nonmonotone"]:
        quality.append(f"{job}: VAF decreased at a higher rank. Check optimization.")
    if choice["at_ceiling"]:
        quality.append(f"{job}: identity ceiling needed. No dimension reduction at VAF 90%.")
    return choice


def record_summaries(rows):
    """Aggregate diagnostics without treating cycles as independent runners."""
    event_rows = defaultdict(list)
    for d in rows.get("event_C", []):
        event_rows[d["id"], d["condition"], d["band"], d["synergy"]].append(d)
    for (rid, cond, b, s), trials in event_rows.items():
        rows["event_record_C"].append(
            dict(
                id=rid,
                condition=cond,
                band=b,
                synergy=s,
                n_cycles=len(trials),
                **{
                    name: np.mean([t[name] for t in trials])
                    for name in ("toe_off_pct", "contact_mean_C", "swing_mean_C")
                },
            )
        )
    for b in BANDS:
        matches = [d for d in rows.get("match_quality", []) if d["band"] == b]
        if not matches:
            continue
        records = {(d["id"], d["condition"]) for d in matches}
        flag_rec = {(d["id"], d["condition"]) for d in matches if d["review"]}
        omitted = defaultdict(list)
        for d in rows.get("cycle_omission", []):
            if d["band"] == b and np.isfinite(d["projected_vaf_pct"]):
                omitted[d["id"], d["condition"]].append(d["projected_vaf_pct"])
        means = [np.mean(v) for v in omitted.values()]
        # Each pairing appears in both condition rows. Count it only once.
        pair = [d for d in matches if d["condition"] == "Pre" and np.isfinite(d["W_pair_cos"])]
        rows["stability_summary"].append(
            dict(
                band=b,
                n_records=len(records),
                flagged_records=len(flag_rec),
                n_component_rows=len(matches),
                flagged_component_rows=sum(bool(d["review"]) for d in matches),
                paired_components=len(pair),
                median_pair_cos=np.median([d["W_pair_cos"] for d in pair]) if pair else None,
                low_pair_cos=sum(d["W_pair_cos"] < 0.8 for d in pair) if pair else None,
                close_assignments=sum(d["assignment_gap"] < 0.05 for d in pair) if pair else None,
                records_with_omissions=len(omitted),
                median_record_omission_vaf_pct=np.median(means) if means else None,
            )
        )


def process(data, cfg, out, jobs=1):
    rows = defaultdict(list)
    ids = list(dict.fromkeys(k[0] for k in data))
    conditions = tuple(dict.fromkeys(k[1] for k in data))
    if not len(ids) or set(data) != {(p, c) for p in ids for c in conditions}:
        raise ValueError("Use one complete set of conditions for every runner.")
    if len(conditions) > 1 and conditions != ("Pre", "Post"):
        raise ValueError("Expected Pre followed by Post.")
    quality = []
    if len(conditions) == 2:
        if len(ids) != cfg.expected_runners:
            quality.append(
                f"{len(ids)} completed pairs. The planned number is {cfg.expected_runners}."
            )
        for rid in ids:
            if len(data[rid, "Pre"]) != len(data[rid, "Post"]):
                quality.append(
                    f"{rid}: unequal numbers of retained cycles. Check the equal-count sensitivity analysis."
                )
    if any(len(seq) < 2 for seq in data.values()):
        quality.append("Single-cycle records lack a cycle omission diagnostic.")
    print("Computing native-time RMS, WPT and spectra ...", flush=True)
    features, scales, arrays = describe_signals(data, cfg, rows)
    aligned, choices, ks, curves = {}, {}, {}, {}
    for r in rows:
        table(out / (r + ".csv"), rows[r])
    records = list(data)
    bundles = {
        rec: dict(
            cycle_names=np.asarray([v.sheet for v in features[rec]]),
            phase_pct=PHASE,
            channels=np.array(CHANNELS),
            bands=np.array(BANDS),
            normalized_rms=arrays[rec],
            divisor=scales[rec[0]],
        )
        for rec in records
    }
    tasks = [((*key, b), arrays[key][:, j]) for key in records for j, b in enumerate(BANDS)]
    pool_context = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else nullcontext(None)
    with pool_context as pool:
        for h, (job, curve) in enumerate(run_map(pool, _curve, tasks, cfg), 1):
            curves[job] = curve
            choices[job] = collect_ranks(job, curve, rows, quality)
            if h % 5 == 0 or len(tasks) <= 10:
                print(f"Fitted {h}/{len(tasks)} recording-by-band models", flush=True)
        table(out / "vaf_curve.csv", rows["vaf_curve"])
        omit_tasks = []
        for j, b in enumerate(BANDS):
            modal = [choices[(*r, b)]["k90"] for r in records]
            k = common_rank(modal, cfg, [curves[(*r, b)] for r in records])
            ks[b] = k
            if k is None:
                quality.append(
                    f"{b}: no admissible reduced common rank. Structure summaries omitted."
                )
            rows["rank_summary"].append(
                dict(
                    band=b,
                    n_records=len(records),
                    common_k=k,
                    rule="fixed" if cfg.common_k else cfg.rank_rule,
                    records_passing_both=sum(
                        curves[(*rec, b)][k].vaf >= 90 and curves[(*rec, b)][k].local.min() >= 75
                        for rec in records
                    )
                    if k
                    else None,
                    records_at_least_90=sum(curves[(*rec, b)][k].vaf >= 90 for rec in records)
                    if k
                    else None,
                    **{f"n_k{q}": modal.count(q) for q in range(1, 9)},
                )
            )
            for rec in records:
                key = (*rec, b)
                sel = choices[key]
                own = curves[key][sel["k90"]]
                bundles[rec].update({f"{b}_individual_W": own.W, f"{b}_individual_C": own.C})
                com = curves[key][k] if k else None
                rows["model_order"].append(
                    dict(
                        id=rec[0],
                        condition=rec[1],
                        band=b,
                        n_cycles=len(data[rec]),
                        **sel,
                        vaf_at_k90=own.vaf,
                        min_local_at_k90=own.local.min(),
                        common_k=k,
                        vaf_common=com.vaf if com else None,
                        min_local_common=com.local.min() if com else None,
                    )
                )
                if k:
                    omit_tasks.append((key, arrays[rec][:, j], com))
            if k:
                aligned[b] = align({r: curves[(*r, b)][k] for r in records}, ids, conditions)
        print("Checking model stability across cycles ...", flush=True)
        omitted = dict(run_map(pool, _omit, omit_tasks, cfg))
    for b, al in aligned.items():
        k = ks[b]
        for s in range(k):
            for m, chan in enumerate(CHANNELS):
                rows["template_W"].append(
                    dict(
                        band=b,
                        synergy=f"S{s + 1}",
                        channel=chan,
                        W=al.ref[m, s],
                        template_iterations=al.iterations,
                    )
                )
        for i, rid in enumerate(ids):
            for u, cond in enumerate(conditions):
                rec = (rid, cond)
                job = (*rec, b)
                fit = curves[job][k]
                key = dict(id=rid, condition=cond, band=b)
                order = al.order[i, u]
                C = fit.C[:, :, order]
                W = al.W[i, u]
                bundles[rec].update({f"{b}_W": W, f"{b}_C": C})
                metrics = temporal(al.C[i, u])
                for t, p in enumerate(PHASE):
                    rows["activation_C"].append(
                        dict(
                            **key,
                            phase_pct=p,
                            **{f"S{q + 1}": c for q, c in enumerate(al.C[i, u, t])},
                        )
                    )
                for h, (sim, score, error) in enumerate(omitted[job]):
                    rows["cycle_omission"].append(
                        dict(
                            **key,
                            omitted_sheet=data[rec][h].sheet,
                            projected_vaf_pct=score,
                            error=error,
                            **{f"S{q + 1}_cos": c for q, c in enumerate(sim[order])},
                        )
                    )
                    if error:
                        quality.append(f"{job}, {data[rec][h].sheet}: {error}")
                for h, trial in enumerate(features[rec]):
                    if trial.toe_pct is None:
                        continue
                    contact, swing = phase_summary(C[h], trial.toe_pct)
                    for q in range(k):
                        rows["event_C"].append(
                            dict(
                                **key,
                                sheet=trial.sheet,
                                synergy=f"S{q + 1}",
                                toe_off_pct=trial.toe_pct,
                                contact_mean_C=contact[q],
                                swing_mean_C=swing[q],
                            )
                        )
                for s, q in enumerate(order):
                    info = dict(**key, synergy=f"S{s + 1}")
                    sim = al.paired_cos[i, s]
                    jack = [d[0][q] for d in omitted[job] if np.isfinite(d[0][q])]
                    flags = []
                    if sim < 0.80:
                        flags.append("pair_cos_lt_0.80")
                    if al.loo_cos[i, s] < 0.80:
                        flags.append("other_runners_cos_lt_0.80")
                    if al.gap[i, s] < 0.05:
                        flags.append("close_assignment")
                    if fit.stability[q] < 0.80:
                        flags.append("start_cos_lt_0.80")
                    if fit.starts and fit.success < 2:
                        flags.append("few_converged_starts")
                    if jack and min(jack) < 0.80:
                        flags.append("omission_cos_lt_0.80")
                    if fit.vaf < 90:
                        flags.append("common_VAF_lt_90")
                    if fit.local.min() < 75:
                        flags.append("local_VAF_lt_75")
                    rows["match_quality"].append(
                        dict(
                            **info,
                            original_col=q + 1,
                            W_pair_cos=sim,
                            assignment_gap=al.gap[i, s],
                            W_other_runners_cos=al.loo_cos[i, s],
                            median_start_cos=fit.stability[q],
                            min_omission_cos=min(jack) if jack else None,
                            n_omission_success=len(jack),
                            review=" | ".join(flags),
                        )
                    )
                    rows["temporal_summary"].append(
                        dict(**info, **{m: v[s] for m, v in metrics.items()})
                    )
                    for m, chan in enumerate(CHANNELS):
                        rows["weights_W"].append(
                            dict(
                                **info,
                                channel=chan,
                                label=cfg.plot_labels[m],
                                W=W[m, s],
                                above_0_30=bool(W[m, s] > 0.30),
                            )
                        )
    record_summaries(rows)
    (out / "arrays").mkdir(exist_ok=True)
    for i, rec in enumerate(records):
        fname = f"arrays/record_{i + 1:03d}.npz"
        np.savez_compressed(out / fname, **bundles[rec])
        rows["array_index"].append(dict(id=rec[0], condition=rec[1], file=fname))
    result = Result(rows, ids, conditions, features, arrays, scales, ks, aligned, choices, quality)
    if len(conditions) == 2:
        paired_tables(result, cfg)
    for name, records_ in rows.items():
        table(out / (name + ".csv"), records_)
    return result


def paired_tables(res, cfg):
    rows, ids = res.rows, res.ids
    n = len(ids)
    K = np.array(
        [[[res.choices[r, c, b]["k90"] for b in BANDS] for c in res.conditions] for r in ids]
    )
    if n >= 2:
        for b, r in zip(BANDS[1:], primary(K[:, 0, 1:], K[:, 1, 1:], cfg)):
            rows["primary_k90"].append(dict(band=b, **r))
    scalar = [(dict(band="Full", metric="k90", synergy="", channel=""), K[:, :, 0])]
    # Direct change-of-change contrasts avoid interpreting "significant in one
    # band" and "not significant in another" as evidence of an interaction.
    for hi in range(2, len(BANDS)):
        for lo in range(1, hi):
            meta = dict(
                band=f"{BANDS[hi]}-{BANDS[lo]}", metric="k90_band_contrast", synergy="", channel=""
            )
            scalar.append((meta, K[:, :, hi] - K[:, :, lo]))
    curves = []
    for band, al in res.aligned.items():
        k = al.W.shape[-1]
        summary = [[temporal(al.C[i, u]) for u in range(2)] for i in range(n)]
        for s in range(k):
            labels = dict(band=band, synergy=f"S{s + 1}")
            for j, m in enumerate(CHANNELS):
                scalar.append(({**labels, "metric": "W", "channel": m}, al.W[:, :, j, s]))
            for name in ("mean_C", "peak_C", "above_half_pct"):
                x = np.array([[d[name][s] for d in pairs] for pairs in summary])
                scalar.append(({**labels, "metric": name, "channel": ""}, x))
            for t, p in enumerate(PHASE):
                curves.append(({**labels, "phase_pct": p}, al.C[:, :, t, s]))
    for j, b in enumerate(BANDS):
        for i, r in enumerate(ids):
            a, z = K[i, :, j]
            rows["paired_k90"].append(dict(id=r, band=b, Pre=a, Post=z, Post_minus_Pre=z - a))
    for meta, x in scalar:
        for rid, (a, z) in zip(ids, x):
            rows["paired_secondary"].append(dict(id=rid, **meta, Pre=a, Post=z, Post_minus_Pre=z - a))
    if n < 2:
        return
    values = np.stack([v for _, v in scalar + curves], axis=2)
    print(
        f"Paired inference, {n} runners. Processing {values.shape[-1]} secondary contrasts ...",
        flush=True,
    )
    stats, trajectory = secondary(values[:, 0, :], values[:, 1, :], cfg, len(scalar))
    rows["secondary_scalars"] = [dict(**meta, **s) for (meta, _), s in zip(scalar, stats)]
    rows["secondary_profiles"] = [dict(**meta, **s) for (meta, _), s in zip(curves, trajectory)]

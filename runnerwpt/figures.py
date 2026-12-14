"""Publication figures from runner-level arrays. No inferred gait events."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from .settings import BAND_LABELS, BANDS, PHASE

INK = "#162F42"
MUTED = "#485D6A"
GRID = "#DBE4E8"
PRE = "#096C85"
POST = "#C2522D"
COLORS = {"Pre": PRE, "Post": POST}


def init():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.titleweight": "bold",
            "axes.titlepad": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#ABBBC4",
            "axes.axisbelow": True,
            "axes.linewidth": 0.7,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "runnerwpt",
            "text.parse_math": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def save(fig, dst, name):
    fig.savefig(
        dst / (name + ".png"), dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.13
    )
    fig.savefig(
        dst / (name + ".svg"),
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.13,
        metadata={"Date": None},
    )
    plt.close(fig)


def legend(fig, conditions, y=1.0):
    items = [Line2D([0], [0], color=COLORS[c], lw=2.2, label=c) for c in conditions]
    fig.legend(
        handles=items,
        ncol=len(items),
        loc="upper right",
        bbox_to_anchor=(0.995, y),
        fontsize=10,
        borderaxespad=0.0,
    )


def title(fig, heading, sub):
    fig.text(0.01, 1.03, heading, weight="bold", fontsize=14, ha="left", va="bottom", color=INK)
    fig.text(0.01, 0.99, sub, fontsize=9, ha="left", va="bottom", color=MUTED)


def vaf_figure(result, folder):
    n = len(result.ids)
    conds = result.conditions
    paired = len(conds) == 2
    fig, ax = plt.subplots(1, 5, figsize=(13, 3.45), sharey=True, squeeze=False)
    highrank = np.arange(1, 9)
    minimum = 100.0
    for j, band in enumerate(BANDS):
        a = ax[0, j]
        for c in conds:
            by = np.array(
                [
                    r["vaf_pct"]
                    for r in result.rows["vaf_curve"]
                    if r["band"] == band and r["condition"] == c
                ]
            ).reshape(n, 8)
            lower, v, upper = np.percentile(by, [25, 50, 75], axis=0)
            minimum = min(minimum, lower.min())
            if n > 1:
                a.fill_between(highrank, lower, upper, color=COLORS[c], alpha=0.14, lw=0)
            a.plot(highrank, v, "o-", ms=3.7, lw=1.7, color=COLORS[c])
        a.axhline(90, ls="--", lw=0.95, color=MUTED)
        k = result.rank_by_band[band]
        if k:
            a.axvline(k, color=INK, ls=":", lw=1.1)
        a.grid(axis="y", lw=0.6, color=GRID)
        a.set(xticks=highrank, xlim=(0.7, 8.3), xlabel="Rank")
        a.set_title(BAND_LABELS[band])
        if j == 0:
            a.set_ylabel("Global VAF (%)")
    ax[0, 0].set_ylim(max(0, 10 * np.floor((minimum - 1) / 10)), 102)
    fig.subplots_adjust(wspace=0.16, left=0.055, right=0.995, bottom=0.16, top=0.81)
    title(
        fig,
        "Reconstruction by model rank",
        ("Median and interquartile range.  " if n > 1 else "")
        + "Dashed line = 90% VAF.  Vertical dotted line = "
        + ("comparison rank." if paired else "display rank.")
        + "  Rank 8 is the identity ceiling.",
    )
    legend(fig, conds, 1.095)
    save(fig, folder, "vaf")


def paired_counts(res, folder):
    fig, axes = plt.subplots(1, 4, figsize=(11.7, 3.75), sharey=True)
    stats = {r["band"]: r for r in res.rows.get("primary_k90", [])}
    for j, b in enumerate(BANDS[1:]):
        ax = axes[j]
        y = np.array([[res.choices[r, c, b]["k90"] for c in res.conditions] for r in res.ids])
        pairs, counts = np.unique(y, axis=0, return_counts=True)
        for (k1, k2), count in zip(pairs, counts):
            ax.plot(
                [0, 1],
                [k1, k2],
                color="#698999",
                lw=0.7 + 3.8 * count / len(y),
                alpha=0.6,
                solid_capstyle="round",
            )
        for h, c in enumerate(res.conditions):
            values, counts = np.unique(y[:, h], return_counts=True)
            ax.scatter(
                np.full(len(values), h),
                values,
                s=180 * counts / len(y) + 16,
                c=COLORS[c],
                zorder=4,
                ec="white",
                lw=0.7,
            )
            for value, count in zip(values, counts):
                ax.text(
                    h + (0.19 if h else -0.19),
                    value,
                    str(count),
                    color=COLORS[c],
                    ha="center",
                    va="center",
                    size=8.5,
                )
        ax.set(
            xticks=[0, 1],
            xticklabels=list(res.conditions),
            yticks=range(1, 9),
            xlim=(-0.39, 1.39),
            ylim=(0.6, 8.4),
        )
        ax.grid(axis="y", lw=0.55, color=GRID)
        ax.set_title(BAND_LABELS[b])
        if j == 0:
            ax.set_ylabel("Individual rank at 90% VAF")
        if b in stats:
            st = stats[b]
            p = st["p_holm"]
            ps = "< 0.001" if p < 0.001 else f"= {p:.3f}"
            ax.set_xlabel(f"Δ = {st['delta_mean']:+.2f}     Holm p {ps}", labelpad=10)
    title(
        fig,
        "Synergy count before and after fatigue",
        f"{len(res.ids)} paired runners.  Labels give the runner count.  Thicker lines represent more pairs.  Δ is mean Post − Pre.",
    )
    fig.subplots_adjust(left=0.055, right=0.99, top=0.82, bottom=0.18, wspace=0.22)
    save(fig, folder, "paired_counts")


def _secondary(res):
    sig_w = set()
    sig_c = {}
    for r in res.rows.get("secondary_scalars", []):
        if r["metric"] == "W" and r["p_max"] < 0.05:
            sig_w.add((r["band"], r["synergy"], r["channel"]))
    for r in res.rows.get("secondary_profiles", []):
        if r["p_max"] < 0.05:
            sig_c.setdefault((r["band"], r["synergy"]), []).append(r["phase_pct"])
    return sig_w, sig_c


def _module_axes(a, b, al, band, q, cfg, signals, compact=False):
    sig_w, sig_c = signals
    cols = np.arange(8)
    n = len(al.ids)
    z = len(al.conditions)
    name = f"S{q + 1}"
    ymax = 0.0
    for j, cond in enumerate(al.conditions):
        w = al.W[:, j, :, q]
        c = al.C[:, j, :, q]
        col = COLORS[cond]
        wmean = w.mean(axis=0)
        wsd = w.std(axis=0, ddof=1) if n >= 2 else None
        width = 0.35 if z == 2 else 0.62
        shift = (j - 0.5) * 0.4 if z == 2 else 0
        a.bar(
            cols + shift,
            wmean,
            width=width,
            color=col,
            alpha=0.93,
            yerr=wsd,
            error_kw=dict(elinewidth=0.75, ecolor=INK, capsize=1.7, capthick=0.7),
        )
        cm = c.mean(axis=0)
        if n >= 2:
            sd = c.std(axis=0, ddof=1)
            b.fill_between(PHASE, cm - sd, cm + sd, color=col, alpha=0.16, linewidth=0)
            ymax = max(ymax, (cm + sd).max())
        ymax = max(ymax, cm.max())
        b.plot(PHASE, cm, color=col, lw=1.55 if compact else 2.0)
    a.axhline(0.30, lw=0.9, color=MUTED, dashes=(3, 3))
    for m in cols:
        if (band, name, f"m{m + 1}") in sig_w:
            a.text(m, 1.11, "*", weight="bold", ha="center", va="center", size=12)
    phases = sig_c.get((band, name), [])
    if phases:
        b.scatter(phases, np.full(len(phases), 1.1 * ymax), s=7, c=INK, marker="s", lw=0)
    a.set_xticks(cols, cfg.plot_labels, fontsize=7.7 if compact else 9)
    a.set(
        xlim=(-0.65, 7.65),
        ylim=(min(-0.02, a.get_ylim()[0]), max(1.17, a.get_ylim()[1])),
        yticks=[0, 0.3, 0.6, 0.9],
    )
    a.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    a.set_ylabel(
        name, rotation=0, weight="bold", labelpad=12, va="center", fontsize=9 if compact else 11
    )
    b.set(xticks=[0, 25, 50, 75, 100], xlim=(0, 100))
    b.set_ylim(min(-0.02 * ymax, b.get_ylim()[0]), 1.2 * ymax)
    b.yaxis.set_major_locator(MaxNLocator(4, prune="upper"))
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, lw=0.55)
        if compact:
            ax.tick_params(labelsize=7.5, pad=2)


def modules(res, folder, cfg):
    sig = _secondary(res)
    multi = len(res.ids) > 1
    note = (
        "Mean ± SD across runners.  "
        if multi
        else "Individual weights and mean activation across cycles.  "
    )
    note += "Dashed line at W = 0.30 is descriptive."
    if sig[0] or sig[1]:
        note += "  * and black marks indicate adjusted p < 0.05."
    for band, al in res.aligned.items():
        k = res.rank_by_band[band]
        fig, axes = plt.subplots(k, 2, figsize=(10.2, 1.83 * k + 1.35), squeeze=False)
        for q in range(k):
            a, b = axes[q]
            _module_axes(a, b, al, band, q, cfg, sig)
        axes[0, 0].set_title("Muscle weights W")
        axes[0, 1].set_title("Activation coefficients C")
        axes[-1, 0].set_xlabel("Muscle")
        axes[-1, 1].set_xlabel("Running cycle (%)")
        h = fig.get_figheight()
        fig.subplots_adjust(
            wspace=0.22, hspace=0.4, top=1 - 0.7 / h, bottom=0.48 / h, left=0.08, right=0.99
        )
        title(fig, f"{BAND_LABELS[band]}    ·    {k} " + ("synergies" if k > 1 else "synergy"), note)
        legend(fig, res.conditions, 1.03 + 0.21 / h)
        save(fig, folder, "synergies_" + band)
    if not all(b in res.aligned for b in BANDS[1:]):
        return
    # A compact view akin to a multi-panel paper figure. Each panel retains its own K.
    heights = [max(res.rank_by_band[b] for b in v) for v in (BANDS[1:3], BANDS[3:])]
    fig = plt.figure(figsize=(15.8, 1.44 * sum(heights) + 2.55))
    outer = fig.add_gridspec(
        2,
        2,
        wspace=0.15,
        hspace=0.30,
        height_ratios=heights,
        left=0.047,
        right=0.99,
        bottom=0.045,
        top=0.935,
    )
    for j, band in enumerate(BANDS[1:]):
        k = res.rank_by_band[band]
        group = outer[j // 2, j % 2].subgridspec(k, 2, hspace=0.50, wspace=0.22)
        al = res.aligned[band]
        for q in range(k):
            a, b = fig.add_subplot(group[q, 0]), fig.add_subplot(group[q, 1])
            _module_axes(a, b, al, band, q, cfg, sig, True)
            if q == 0:
                a.set_title(BAND_LABELS[band] + "    /    Weights W", fontsize=11, loc="left")
                b.set_title("Activation C", fontsize=10, loc="left")
            if q == k - 1:
                b.set_xlabel("Running cycle (%)", fontsize=8)
                a.set_xlabel("Muscle", fontsize=8)
    fig.text(0.015, 1.015, "Frequency-specific muscle synergies", weight="bold", size=15)
    fig.text(0.015, 0.985, note + "  Labels are local to each panel.", size=9, color=MUTED)
    legend(fig, res.conditions, 1.035)
    save(fig, folder, "four_bands")


def time_frequency(res, folder, cfg):
    # Average cycles within a runner, then runners equally.
    means = {
        c: np.mean([res.arrays[r, c].mean(0)[1:] for r in res.ids], axis=0) for c in res.conditions
    }
    top = max(v.max() for v in means.values())
    if len(means) == 2:
        means["Post_minus_Pre"] = means["Post"] - means["Pre"]
    tedges = np.r_[0, np.arange(0.5, 100, 1), 100]
    for name, x in means.items():
        difference = name == "Post_minus_Pre"
        hi = max(np.abs(x).max(), 1.0e-10) if difference else top
        fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.25), sharex=True, sharey=True)
        for m, ax in enumerate(axes.flat):
            im = ax.pcolormesh(
                tedges,
                np.arange(5) * 62.5,
                x[:, :, m],
                shading="flat",
                vmin=-hi if difference else 0,
                vmax=hi,
                cmap="RdBu_r" if difference else "viridis",
                rasterized=True,
            )
            ax.set(
                xticks=[0, 25, 50, 75, 100], yticks=np.arange(5) * 62.5, xlim=(0, 100), ylim=(0, 250)
            )
            ax.set_title(cfg.plot_labels[m])
            if m % 4 == 0:
                ax.set_ylabel("Nominal band (Hz)")
            if m >= 4:
                ax.set_xlabel("Running cycle (%)")
        fig.subplots_adjust(left=0.07, right=0.915, hspace=0.40, wspace=0.14, bottom=0.12, top=0.865)
        ax = fig.add_axes([0.94, 0.17, 0.012, 0.68])
        fig.colorbar(im, cax=ax)
        text = "Post − Pre" if difference else name
        title(
            fig,
            "Time–frequency distribution    ·    " + text,
            "Mean normalized packet RMS.  Four nominal bands, without smoothing across frequency.",
        )
        save(fig, folder, "rms_map_" + name)


def spectrum(res, folder, cfg):
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.3), sharex=True, sharey=True)
    f = next(iter(res.features.values()))[0].f
    for m, ax in enumerate(axes.flat):
        ax.axvspan(0, 250, color="#F0F5F6", lw=0)
        for edge in (62.5, 125, 187.5, 250):
            ax.axvline(edge, lw=0.6, color="#98AEB6", ls="--")
        for c in res.conditions:
            p = np.stack(
                [np.mean([t.psd[:, m] for t in res.features[r, c]], axis=0) for r in res.ids]
            )
            y = (p / p.max(1, keepdims=True)).mean(0)
            ax.plot(f, 10 * np.log10(np.maximum(y, 1.0e-10)), color=COLORS[c], lw=1.2)
        ax.set(
            ylim=(-55, 2),
            xlim=(0, 500),
            xticks=[0, 125, 250, 375, 500],
            yticks=[-50, -40, -30, -20, -10, 0],
        )
        ax.set_title(cfg.plot_labels[m])
        if m % 4 == 0:
            ax.set_ylabel("Relative PSD (dB)")
        if m >= 4:
            ax.set_xlabel("Frequency (Hz)")
        ax.grid(axis="y", color=GRID, lw=0.6)
    fig.subplots_adjust(top=0.86, bottom=0.12, wspace=0.13, hspace=0.44, left=0.06, right=0.985)
    title(
        fig,
        "Spectral quality check",
        "Welch PSD relative to each record’s peak.  Shading covers the four WPT bands.  Curves stop at 500 Hz.",
    )
    legend(fig, res.conditions, 1.07)
    save(fig, folder, "spectrum")


def response_plot(res, folder):
    data = res.rows["packet_response"]
    f = np.array([row["Hz"] for row in data])
    fig, ax = plt.subplots(figsize=(10.3, 3.2))
    for k in [62.5, 125, 187.5, 250]:
        ax.axvline(k, ls=":", color=MUTED, lw=0.8)
    for b, c in zip(BANDS[1:], (PRE, "#CC741E", "#62539F", "#267A51")):
        ax.plot(f, [100 * row[b] for row in data], label=BAND_LABELS[b], color=c, lw=2.0)
    ax.set(
        xlim=(0, 450),
        ylim=(0, 103),
        xticks=[0, 62.5, 125, 187.5, 250, 300, 350, 400, 450],
        yticks=[0, 25, 50, 75, 100],
        xlabel="Input frequency (Hz)",
        ylabel="Energy allocation (%)",
    )
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(loc="center right", ncol=1, fontsize=9)
    fig.subplots_adjust(left=0.072, bottom=0.18, right=0.975, top=0.895)
    title(
        fig,
        "Wavelet packet selectivity",
        "Analysis-filter response.  Vertical lines mark nominal boundaries.  The four displayed packets can share energy.",
    )
    save(fig, folder, "packet_response")


def render(result, out, cfg):
    init()
    folder = Path(out) / "figures"
    folder.mkdir(exist_ok=True)
    vaf_figure(result, folder)
    if len(result.conditions) == 2:
        paired_counts(result, folder)
    modules(result, folder, cfg)
    time_frequency(result, folder, cfg)
    spectrum(result, folder, cfg)
    if result.rows.get("packet_response"):
        response_plot(result, folder)

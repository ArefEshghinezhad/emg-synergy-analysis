"""Dominant-leg runner EMG. Run 'python run.py --help' or see START_FA.html."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from runnerwpt import __version__
from runnerwpt.analysis import process
from runnerwpt.data import Record, discover, load_data, table
from runnerwpt.sensitivity import run as sensitivity
from runnerwpt.settings import Config
from runnerwpt.signals import packet_paths

BASE = Path(__file__).resolve().parent


def args_for(argv=None):
    parser = argparse.ArgumentParser(
        description="WPT–NMF for paired running cycles, recorded from the dominant leg."
    )
    parser.add_argument(
        "mode",
        choices=["sample", "study", "check"],
        help="sample = one file, study = paired cohort, check = validate files without model fitting",
    )
    parser.add_argument(
        "input", type=Path, help="Single .xlsx or the parent directory holding both conditions"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results"),
        help="Output parent. A new subfolder is created per run.",
    )
    parser.add_argument(
        "--config", type=Path, default=BASE / "study.json", help="Protocol settings JSON"
    )
    parser.add_argument(
        "--pairs", type=Path, help="Optional list with id,pre,post paths relative to input"
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Use only complete pairs, logging all unmatched IDs",
    )
    parser.add_argument(
        "--condition",
        choices=["Pre", "Post"],
        help="Label for single-file output. Defaults to Post except for Pre.xlsx",
    )
    parser.add_argument(
        "--events", type=Path, help="Optional event list for verified contact-to-contact cycles"
    )
    parser.add_argument("--exclude", type=Path, help="Optional sheet exclusions with reasons")
    parser.add_argument("--jobs", type=int, default=1, help="Number of worker processes, e.g. 2")
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="Repeat k90 estimation for preprocessing variants and one-cycle omissions",
    )
    parser.add_argument("--no-figures", action="store_true", help="Skip PNG and SVG output")
    parser.add_argument(
        "--fix-k",
        type=int,
        dest="common_k",
        help="Override comparison K only. Individual k90 remains data-driven.",
    )
    parser.add_argument(
        "--rank-rule",
        choices=("coverage", "mode"),
        help="Comparison rank selection within each band.",
    )
    parser.add_argument("--rms-ms", type=float, help="Override centered RMS span in ms")
    parser.add_argument("--wavelet", help="Override orthogonal wavelet, e.g. sym8")
    parser.add_argument(
        "--bandpass-hz",
        nargs=2,
        type=float,
        metavar=("LOW", "HIGH"),
        help="Apply an additional band-pass only when appropriate",
    )
    parser.add_argument("--notch-hz", type=int, choices=(50, 60), help="Optional line notch Q=30")
    parser.add_argument("--normalization", choices=("shared_peak", "shared_p95"))
    parser.add_argument("--starts", type=int, help="Override NMF starts per optimized rank")
    parser.add_argument(
        "--jackknife-starts", type=int, help="Number of starts per omission fit, 0 disables"
    )
    parser.add_argument(
        "--equalize-cycles",
        action="store_true",
        default=None,
        help="Retain first min(nPre,nPost) valid sheets for each runner",
    )
    a = parser.parse_args(argv)
    if a.jobs < 1:
        parser.error("--jobs must be positive.")
    if a.mode == "check" and a.sensitivity:
        parser.error("--sensitivity requires sample or study.")
    return a


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_meta(out, metadata):
    path = out / "run.json"
    tmp = out / "run.tmp"
    tmp.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def main(argv=None):
    args = args_for(argv)
    t0 = perf_counter()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out = args.out.expanduser().resolve() / (args.mode + "_" + stamp)
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output: {out}", flush=True)
    meta = {
        "version": __version__,
        "started_utc": utc(),
        "status": "validating",
        "mode": args.mode,
        "environment": dict(
            python=platform.python_version(),
            system=platform.system(),
            packages={
                p: version(p)
                for p in [
                    "numpy",
                    "scipy",
                    "scikit-learn",
                    "PyWavelets",
                    "matplotlib",
                    "openpyxl",
                    "threadpoolctl",
                ]
            },
        ),
        "paired_direction": "Post minus Pre",
        "limb": "dominant only",
        "sensitivity_requested": args.sensitivity,
        "jobs": args.jobs,
        "events_requested": bool(args.events),
    }
    write_meta(out, meta)
    try:
        override = {
            name: getattr(args, name)
            for name in asdict(Config())
            if getattr(args, name, None) is not None
        }
        cfg = Config.read(args.config, override)
        meta.update(
            config=asdict(cfg),
            level=cfg.level,
            window_samples=2 * cfg.half_window + 1,
            guard_samples=cfg.edge_samples,
            packet_paths=packet_paths(cfg)[:4],
            extension="reflect + right fill to 2^J multiple, then periodization",
            phase_grid="0..100 inclusive in steps of 1 percent",
            code_hashes={
                str(p.relative_to(BASE)): sha256(p.read_bytes()).hexdigest()
                for p in [BASE / "run.py", *sorted((BASE / "runnerwpt").glob("*.py"))]
            },
        )
        path = args.input.expanduser().resolve(strict=True)
        cohort = path.is_dir()
        if args.mode == "study" and not cohort:
            raise ValueError("study expects a folder with paired workbooks.")
        if args.mode == "sample" and cohort:
            raise ValueError("sample expects one .xlsx file.")
        if cohort:
            if args.condition:
                raise ValueError("Do not set --condition for a cohort.")
            records, pairs = discover(path, args.pairs)
            table(out / "pairs_audit.csv", pairs)
            missing = sum(not p["complete"] for p in pairs)
            meta.update(complete_pairs=len(records) // 2, incomplete_pairs=missing)
            if missing and not args.allow_incomplete:
                raise ValueError(
                    f"{missing} incomplete pair(s). Review pairs_audit.csv. Use --allow-incomplete only to exclude unmatched runners explicitly."
                )
            if not records:
                raise ValueError("No complete Pre/Post pairs.")
            print(f"{len(records) // 2} complete pairs, {missing} incomplete.", flush=True)
        else:
            if args.pairs or args.allow_incomplete:
                raise ValueError("Pairing options require a study folder.")
            if path.suffix.lower() != ".xlsx":
                raise ValueError("Expected a .xlsx file.")
            cond = args.condition or ("Pre" if path.stem.casefold() == "pre" else "Post")
            records = [Record("Example", cond, path)]
        meta["inputs"] = [
            dict(id=r.runner, condition=r.condition, sha256=sha256(r.path.read_bytes()).hexdigest())
            for r in records
        ]
        meta["list_hashes"] = {
            n: sha256(p.read_bytes()).hexdigest()
            for n, p in [("pairs", args.pairs), ("exclude", args.exclude), ("events", args.events)]
            if p
        }
        write_meta(out, meta)
        data, audit = load_data(records, cfg, out, exclusions=args.exclude, events=args.events)
        meta.update(
            retained_cycles=sum(map(len, data.values())),
            excluded_cycles=sum(r["status"] != "included" for r in audit),
            records=len(records),
            runners=len({r.runner for r in records}),
        )
        print(
            f"Validated {len(records)} recording(s) and {meta['retained_cycles']} retained cycles.",
            flush=True,
        )
        if args.mode != "check":
            meta["status"] = "fitting"
            write_meta(out, meta)
            with threadpool_limits(limits=1):
                res = process(data, cfg, out, jobs=args.jobs)
                meta["common_ranks"] = res.rank_by_band
                if args.sensitivity:
                    failed = sensitivity(data, res, cfg, out, args.jobs)
                    meta["failed_sensitivity_settings"] = failed
            meta.update(
                status="reporting",
                warnings=res.quality,
                review_flags=sum(bool(u["review"]) for u in res.rows.get("match_quality", [])),
            )
            write_meta(out, meta)
            if not args.no_figures:
                print("Drawing figures ...", flush=True)
                from runnerwpt.figures import render

                render(res, out, cfg)
            from runnerwpt.report import report

            report(res, out, cfg, meta, audit)
        meta.update(
            status="complete_with_warnings"
            if (
                meta.get("warnings")
                or meta.get("failed_sensitivity_settings")
                or meta.get("incomplete_pairs")
                or meta.get("review_flags")
                or any(x["note"] for x in audit)
            )
            else "complete",
            ended_utc=utc(),
            seconds=round(perf_counter() - t0, 3),
        )
        write_meta(out, meta)
        print(
            f"{meta['status']}. Open {out / ('cycle_audit.csv' if args.mode == 'check' else 'report.html')}"
        )
        return out
    except Exception as e:
        meta.update(status="failed", error=str(e), ended_utc=utc())
        write_meta(out, meta)
        raise


def cli():
    mp.freeze_support()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        main()
    except (OSError, ValueError, TypeError) as e:
        print(f"Stopped: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(cli())

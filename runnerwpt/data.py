"""Read-only XLSX input, deterministic pairing and cycle audit."""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from numbers import Real
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from .settings import CHANNELS, CONDITIONS


def text_key(s):
    return unicodedata.normalize("NFC", str(s).strip()).casefold()


def safe_cell(v):
    # Prevent untrusted filenames, labels and worksheet names becoming Excel formulas.
    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + v
    if isinstance(v, (float, np.floating)) and not np.isfinite(v):
        return ""
    return v


def table(path, rows, fields=None):
    if not rows and not fields:
        return
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()
        for row in rows:
            out.writerow({k: safe_cell(v) for k, v in row.items()})


def read_list(path, fields):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        src = csv.DictReader(f)
        if (
            not src.fieldnames
            or len(src.fieldnames) != len(set(src.fieldnames))
            or not set(fields) <= set(src.fieldnames)
        ):
            raise ValueError(f"{path.name} needs the headers {','.join(fields)}.")
        rows = []
        for i, r in enumerate(src, 2):
            if None in r or any(not (r[k] or "").strip() for k in fields):
                raise ValueError(
                    f"{path.name}, row {i}: check the columns and fill every required field."
                )
            rows.append(tuple(r[k].strip() for k in fields))
    return rows


@dataclass(frozen=True)
class Record:
    runner: str
    condition: str
    path: Path


@dataclass
class Cycle:
    sheet: str
    x: np.ndarray
    toe_off: int | None = None  # 1-based EMG sample, excluding header

    @property
    def digest(self):
        return sha256(np.ascontiguousarray(self.x, dtype="<f8").tobytes()).hexdigest()


def discover(root, manifest=None):
    """Two layouts or an explicit manifest. Aliases differing only in case are rejected."""
    root = Path(root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Choose the parent folder containing the Pre and Post files.")
    by_id = defaultdict(dict)
    assigned = set()
    identifiers = {}

    def add(rid, cond, path):
        if not rid or not rid.strip():
            raise ValueError("Missing runner ID.")
        key = text_key(rid)
        if key in identifiers and identifiers[key] != rid:
            raise ValueError(f"Ambiguous runner IDs: {rid!r} and {identifiers[key]!r}.")
        identifiers[key] = rid
        path = path.resolve()
        if not path.is_relative_to(root):
            raise ValueError("All input files must be under the data directory.")
        if path.suffix.lower() != ".xlsx":
            raise ValueError("Expected an .xlsx workbook.")
        if path in assigned or cond in by_id[rid]:
            raise ValueError(f"Duplicate file or repeated ID/condition: {rid} {cond}.")
        assigned.add(path)
        by_id[rid][cond] = path

    if manifest:
        for rid, pre, post in read_list(Path(manifest), ("id", "pre", "post")):
            for c, p in zip(CONDITIONS, (pre, post)):
                add(rid, c, root / p)
    else:
        for p in sorted(root.glob("*/*"), key=lambda f: f.as_posix().casefold()):
            if (
                not p.is_file()
                or p.name.startswith(("~$", "."))
                or p.parent.name.startswith(".")
                or p.suffix.lower() != ".xlsx"
            ):
                continue
            folder, stem = p.parent.name, p.stem
            is_cond_dir = text_key(folder) in ("pre", "post")
            is_cond_file = text_key(stem) in ("pre", "post")
            if is_cond_dir and is_cond_file:
                raise ValueError(f"Ambiguous path {folder}/{p.name}. Provide a manifest.")
            if is_cond_file:
                add(folder, text_key(stem).capitalize(), p)
            elif is_cond_dir:
                add(stem, text_key(folder).capitalize(), p)
            else:
                raise ValueError(
                    f"Unexpected workbook {folder}/{p.name}. Use a manifest or relocate the workbook."
                )
    if not by_id:
        raise ValueError(
            "No pairs found. Use DATA/R01/Pre.xlsx and DATA/R01/Post.xlsx, or DATA/Pre/R01.xlsx and DATA/Post/R01.xlsx."
        )
    valid, audit = [], []
    for rid in sorted(by_id, key=text_key):
        d = by_id[rid]
        ok = {c: c in d and d[c].is_file() for c in CONDITIONS}
        audit.append(
            dict(id=rid, pre_file=ok["Pre"], post_file=ok["Post"], complete=all(ok.values()))
        )
        if all(ok.values()):
            valid.extend(Record(rid, c, d[c]) for c in CONDITIONS)
    return valid, audit


def row_values(ws):
    # Ignore formatting-only rows at the end. Gaps inside a cycle are errors.
    rows = iter(ws.iter_rows(values_only=True))
    header = next(rows, None)
    if not header:
        raise ValueError("No header in row 1.")
    columns = {}
    for j, v in enumerate(header):
        if v is None or not str(v).strip():
            continue
        z = re.fullmatch(r"m\s*0*([1-8])", str(v).strip(), re.I)
        if not z:
            raise ValueError(f"Unexpected column {v!r}. Use only m1 through m8.")
        key = "m" + z[1]
        if key in columns:
            raise ValueError(f"Duplicate column {key}.")
        columns[key] = j
    missing = [s for s in CHANNELS if s not in columns]
    if missing:
        raise ValueError("Missing columns " + ", ".join(missing))
    positions = [columns[k] for k in CHANNELS]
    data = []
    gap = None
    for line, row in enumerate(rows, 2):
        if all(x is None for x in row):
            if gap is None:
                gap = line
            continue
        if gap is not None:
            raise ValueError(f"Empty row {gap} inside cycle.")
        if any(v is not None and i not in positions for i, v in enumerate(row)):
            raise ValueError(f"Unlabelled value in row {line}.")
        vals = [row[j] if j < len(row) else None for j in positions]
        for name, v in zip(CHANNELS, vals):
            if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v):
                raise ValueError(f"Missing, formula or non-numeric cell at Excel row {line}, {name}.")
        data.append(vals)
    x = np.asarray(data, dtype=np.float64)
    if x.size == 0:
        raise ValueError("Empty cycle.")
    for j, m in enumerate(CHANNELS):
        a = x[:, j]
        if np.ptp(a) == 0:
            raise ValueError(f"{m} is flat.")
        if a.min() >= 0 or a.max() <= 0:
            raise ValueError(f"{m} has one sign. Supply bipolar, unrectified EMG.")
        if any(np.array_equal(a, x[:, h]) or np.array_equal(a, -x[:, h]) for h in range(j)):
            raise ValueError(f"Duplicate or polarity-inverted channel at {m}.")
    return x


def optional_sheet_data(path, field):
    if not path:
        return {}
    d = {}
    for rid, cond, sheet, val in read_list(Path(path), ("id", "condition", "sheet", field)):
        key = (rid, cond, sheet)
        if cond not in CONDITIONS or key in d:
            raise ValueError(f"Bad condition or duplicate entry for {key} in {path}.")
        d[key] = val
    return d


def load_data(records, cfg, out, *, exclusions=None, events=None):
    """Return one list per workbook. Never drop invalid cycles silently."""
    omit = optional_sheet_data(exclusions, "reason")
    toe = optional_sheet_data(events, "toe_off_sample")
    store, seen, audit, issues = {}, {}, [], []
    for r in records:
        rec = (r.runner, r.condition)
        store[rec] = []
        base = dict(id=r.runner, condition=r.condition)
        try:
            wb = load_workbook(r.path, read_only=True, data_only=False, keep_links=False)
        except (OSError, ValueError, KeyError, InvalidFileException, BadZipFile) as e:
            issues.append(f"{rec}: {e}")
            audit.append(dict(**base, status="error", note=str(e)))
            continue
        try:
            for ws in wb.worksheets:
                name = ws.title
                key = (*rec, name)
                entry = {**base, "sheet": name, "status": "included", "note": ""}
                audit.append(entry)
                if key in omit:
                    entry.update(status="excluded_by_list", note=omit.pop(key))
                    continue
                try:
                    if ws.sheet_state != "visible":
                        raise ValueError("Hidden sheet. Make it visible or exclude it with a reason.")
                    x = row_values(ws)
                    n = len(x)
                    if n <= 2 * cfg.edge_samples + 2:
                        raise ValueError(
                            f"Cycle has {n} samples. Need > {2 * cfg.edge_samples + 2} for this wavelet and RMS window."
                        )
                    value = None
                    if events:
                        if key not in toe:
                            raise ValueError(f"Missing toe_off_sample for {key}.")
                        value = int(toe.pop(key))
                        if not 1 < value < n:
                            raise ValueError(f"toe_off_sample must be between 2 and {n - 1}.")
                    cycle = Cycle(name, x, value)
                    keyhash = cycle.digest
                    if keyhash in seen:
                        raise ValueError(f"Same EMG data as {seen[keyhash]}. Check for copying.")
                    seen[keyhash] = key
                    store[rec].append(cycle)
                    corr = np.corrcoef(x.T)
                    corr = np.max(np.abs(corr - np.eye(8)))
                    ratio = np.max(np.abs(x - x.mean(0)) / x.std(0))
                    plateau = max(max((a == a.min()).sum(), (a == a.max()).sum()) for a in x.T)
                    warnings = []
                    if corr > 0.95:
                        warnings.append("High absolute channel correlation")
                    if ratio > 12:
                        warnings.append("Large peak to SD")
                    if plateau >= max(5, 0.005 * n):
                        warnings.append("Check repeated extreme values")
                    entry.update(
                        samples=n,
                        window_ms=1000 * n / cfg.sampling_hz,
                        first_last_ms=1000 * (n - 1) / cfg.sampling_hz,
                        max_abs_channel_r=corr,
                        max_peak_to_sd=ratio,
                        max_repeated_extreme=plateau,
                        toe_off_sample=value,
                        raw_sha256=keyhash,
                        note=" | ".join(warnings),
                    )
                except (ValueError, TypeError) as e:
                    issues.append(f"{key}: {e}")
                    entry.update(status="error", note=str(e))
            if not store[rec]:
                issues.append(f"{rec}: no retained cycles.")
        finally:
            wb.close()
    for key in list(omit) + list(toe):
        issues.append(f"Unused sheet entry {key}. Check exact ID, Pre/Post and sheet name.")
    if cfg.equalize_cycles and len(records) > 1:
        for rid, cond in store:
            n = min(len(store[rid, c]) for c in CONDITIONS)
            for extra in store[rid, cond][n:]:
                for entry in audit:
                    if (entry["id"], entry["condition"], entry.get("sheet")) == (
                        rid,
                        cond,
                        extra.sheet,
                    ):
                        entry.update(
                            status="excluded_balance",
                            note="Kept first n matched counts in workbook order.",
                        )
            store[rid, cond] = store[rid, cond][:n]
    table(out / "cycle_audit.csv", audit)
    if issues:
        (out / "input_errors.txt").write_text("\n".join(issues), encoding="utf-8")
        raise ValueError(f"Input check failed. {issues[0]} See cycle_audit.csv and input_errors.txt.")
    return store, audit

"""Compare local analysis code and configuration to a private RunnerWPT run.json."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

from runnerwpt import __version__

ROOT = Path(__file__).resolve().parent


def read_object(path):
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object.")
    return obj


def check(record, root=ROOT):
    """Only read known local sources. Never open a path from the supplied JSON."""
    if not isinstance(record.get("code_hashes"), dict) or not isinstance(record.get("config"), dict):
        raise ValueError("The file must contain code_hashes and config.")
    files = [root / "run.py", *sorted((root / "runnerwpt").glob("*.py"))]
    actual = {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in files
    }
    logged = {k.replace("\\", "/"): v for k, v in record["code_hashes"].items()}
    issues = []
    if len(logged) != len(record["code_hashes"]) or logged.keys() != actual.keys():
        issues.append("The set of recorded Python files differs.")
    for key, digest in actual.items():
        if logged.get(key) != digest:
            issues.append(f"Source differs or is missing from the record: {key}")
    if record.get("version") != __version__:
        issues.append("The software version differs.")
    cfg = read_object(root / "study.json")
    if set(cfg) != set(record["config"]):
        issues.append("The set of configuration keys differs.")
    for key, expected in cfg.items():
        if key not in record["config"] or record["config"][key] != expected:
            issues.append(f"Effective setting differs: {key}")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Path to the saved run.json")
    args = parser.parse_args()
    try:
        record = read_object(args.run)
        issues = check(record)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if issues:
        print("Differences detected. Review configuration overrides and source versions.")
        for message in issues:
            print("-", message)
    else:
        print("MATCH: recorded Python sources, version and effective study.json settings.")
    if record.get("mode") != "study":
        print("Note: this was not a paired study run.")
    if record.get("status") == "complete_with_warnings":
        print("Note: the run finished with warnings. Review the private report.")
    elif record.get("status") != "complete":
        print("Note: the run is incomplete or its status is unknown.")
    if record.get("sensitivity_requested") is not True:
        print("Note: sensitivity analysis was not requested.")
    if record.get("failed_sensitivity_settings"):
        print("Note: at least one sensitivity setting failed. Review the private report.")
    print("This comparison does not validate inputs, the environment or statistical results.")
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())

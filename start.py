"""Optional local file picker. See START_FA.html for a Persian walkthrough."""

from __future__ import annotations

import multiprocessing
import os
import sys
import webbrowser
from pathlib import Path

BASE = Path(__file__).resolve().parent
ACTIONS = {
    "1": ("sample", "Post", True),
    "2": ("check", None, False),
    "3": ("study", None, False),
    "4": ("study", None, True),
    "5": ("sample", "Pre", True),
}


def select_path(directory):
    """Fall back to a text prompt when Tk or a graphical display is unavailable."""
    prompt = (
        "Choose the folder containing the runner folders"
        if directory
        else "Choose one .xlsx workbook"
    )
    if "--text" not in sys.argv:
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError:
            pass
        else:
            top = None
            try:
                top = tk.Tk()
                top.withdraw()
                if directory:
                    return filedialog.askdirectory(parent=top, title=prompt, mustexist=True)
                return filedialog.askopenfilename(
                    parent=top, title=prompt, filetypes=[("Excel workbook", "*.xlsx")]
                )
            except tk.TclError:
                pass
            finally:
                if top is not None:
                    top.destroy()
    return input(prompt + "\nPath > ").strip().strip('"')


def build_args(choice, path):
    mode, condition, sensitivity = ACTIONS[choice]
    args = [mode, str(path), "--out", str(BASE / "results")]
    if condition:
        args.extend(["--condition", condition])
    if sensitivity:
        args.append("--sensitivity")
    if mode == "study":
        args.extend(["--jobs", str(min(2, os.cpu_count() or 1))])
    return args


def launch():
    print("""
    RUNNER WPT    |    Dominant leg, 2,000 Hz by default
    ------------------------------------------------------
    Read START_FA.html first. Settings come from study.json.

    1   Analyze ONE Post workbook, including sensitivity
    2   Check study folder and pairing, no model fitting
    3   Run the paired study
    4   Run the paired study with sensitivity (slower)
    5   Analyze ONE Pre workbook, including sensitivity
    0   Exit
    """)
    choice = input("Select 0-5 > ").strip()
    if choice not in ACTIONS:
        if choice == "0":
            return 0
        print("No valid option selected.")
        return 2
    raw = select_path(ACTIONS[choice][0] != "sample")
    if not raw:
        print("Canceled.")
        return 0
    try:
        from run import main

        out = main(build_args(choice, Path(raw).expanduser()))
    except ImportError as exc:
        print(f"{exc}\nInstall the packages with python -m pip install -r requirements.txt")
        return 2
    except (OSError, ValueError, TypeError) as exc:
        print(f"Stopped. {exc}")
        return 2
    report = out / "report.html"
    if report.is_file() and input(
        "Open local HTML report in your browser? [y/N] "
    ).strip().lower() in ("y", "yes"):
        webbrowser.open(report.as_uri())
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        sys.exit(launch())
    except (EOFError, KeyboardInterrupt):
        print("\nCanceled.")
        sys.exit(130)

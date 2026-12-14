import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from runnerwpt.data import (
    Record,
    discover,
    load_data,
    optional_sheet_data,
    row_values,
    table,
)
from runnerwpt.settings import CHANNELS, Config


class Sheet:
    sheet_state = "visible"

    def __init__(self, vals, name="Sheet1", headers=CHANNELS):
        self.title = name
        self.rows = [list(headers), *vals]

    def iter_rows(self, values_only=True):
        return iter(self.rows)


def small_sheet():
    return Sheet([list(range(1, 9)), list(range(-8, 0)), list(range(1, 9))])


class DataTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def touch(self, name):
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
        return p

    def test_folder_modes(self):
        self.touch("Pre/R10.xlsx")
        self.touch("Post/R10.xlsx")
        self.touch("Pre/R01.xlsx")
        self.touch("Post/R01.xlsx")
        self.touch("Post/~$R01.xlsx")
        self.touch("R02/Pre.xlsx")
        self.touch("R02/Post.xlsx")
        self.touch("R04/Post.xlsx")
        records, audit = discover(self.dir)
        self.assertEqual([r.runner for r in records], ["R01", "R01", "R02", "R02", "R10", "R10"])
        self.assertEqual([r.condition for r in records], ["Pre", "Post"] * 3)
        self.assertFalse(next(r for r in audit if r["id"] == "R04")["complete"])

    def test_duplicate_and_case_collisions(self):
        self.touch("Pre/R1.xlsx")
        self.touch("R1/Pre.xlsx")
        with self.assertRaises(ValueError):
            discover(self.dir)
        self.touch("Post/r1.xlsx")
        with self.assertRaises(ValueError):
            discover(self.dir)

    def test_manifest_no_id_loss_or_file_reuse(self):
        self.touch("R/one.xlsx")
        self.touch("R/two.xlsx")
        manifest = self.dir / "pairs.csv"
        manifest.write_text("id,pre,post\n001,R/one.xlsx,R/two.xlsx\n")
        r, a = discover(self.dir, manifest)
        self.assertEqual(r[0].runner, "001")
        manifest.write_text("id,pre,post\n001,R/one.xlsx,R/one.xlsx\n")
        with self.assertRaises(ValueError):
            discover(self.dir, manifest)

    def test_missing_sign_flat_or_duplicate(self):
        for vals in [(0.0, 0.0, 0.0), (1.0, 2.0, 3.0), (2.0, -7.0, 2.0)]:
            ws = small_sheet()
            for i, v in enumerate(vals, 1):
                ws.rows[i][0] = v
            with self.assertRaises(ValueError):
                row_values(ws)

    def test_unsafe_cells(self):
        for value in [True, None, "7", np.inf, np.nan, "=A2", " "]:
            ws = small_sheet()
            ws.rows[2][1] = value
            with self.assertRaisesRegex(ValueError, "row 3, m2"):
                row_values(ws)

    def test_bad_header_and_gaps(self):
        for value in ["m1", "m9", "time", None]:
            ws = small_sheet()
            ws.rows[0][2] = value
            with self.assertRaises(ValueError):
                row_values(ws)
        ws = small_sheet()
        ws.rows.insert(2, [None] * 8)
        with self.assertRaisesRegex(ValueError, "Empty row 3"):
            row_values(ws)

    def test_channel_order_and_blank_tail(self):
        ws = small_sheet()
        for r in ws.rows:
            r.reverse()
        ws.rows.append([None] * 8)
        np.testing.assert_array_equal(row_values(ws)[0], np.arange(1, 9))

    def test_duplicate_recordings_blocked(self):
        y = np.random.default_rng(10).normal(size=(600, 8)).tolist()
        wb = SimpleNamespace(worksheets=[Sheet(y)], close=lambda: None)
        rec = [Record("R01", c, self.dir / (c + ".xlsx")) for c in ("Pre", "Post")]
        with patch("runnerwpt.data.load_workbook", return_value=wb):
            with self.assertRaisesRegex(ValueError, "Same EMG data"):
                load_data(rec, Config(), self.dir)
        self.assertTrue((self.dir / "input_errors.txt").exists())

    def test_events_and_exclusions(self):
        rng = np.random.default_rng(42)
        wb = SimpleNamespace(
            worksheets=[Sheet(rng.normal(size=(800, 8)).tolist(), name) for name in ["A", "B"]],
            close=lambda: None,
        )
        rec = [Record("Example", "Post", self.dir / "Post.xlsx")]
        e = self.dir / "events.csv"
        x = self.dir / "exclude.csv"
        e.write_text("id,condition,sheet,toe_off_sample\nExample,Post,A,225\n")
        x.write_text("id,condition,sheet,reason\nExample,Post,B,Equipment issue\n")
        with patch("runnerwpt.data.load_workbook", return_value=wb):
            d, a = load_data(rec, Config(), self.dir, exclusions=x, events=e)
            self.assertEqual(len(d["Example", "Post"]), 1)
            self.assertEqual(d["Example", "Post"][0].toe_off, 225)
            self.assertEqual(a[1]["status"], "excluded_by_list")
            e.write_text("id,condition,sheet,toe_off_sample\nExample,Post,A,880\n")
            with self.assertRaises(ValueError):
                load_data(rec, Config(), self.dir, exclusions=x, events=e)

    def test_duplicate_events_error(self):
        e = self.dir / "events.csv"
        e.write_text("id,condition,sheet,toe_off_sample\nExample,Post,A,25\nExample,Post,A,212\n")
        with self.assertRaises(ValueError):
            optional_sheet_data(e, "toe_off_sample")

    def test_excel_formula_protection(self):
        p = self.dir / "a.csv"
        table(p, [dict(id="=SomeText", value=-1.5, channel="TA")])
        with p.open(encoding="utf-8-sig") as f:
            row = next(csv.DictReader(f))
        self.assertEqual(row["id"], "'=SomeText")
        self.assertEqual(row["value"], "-1.5")

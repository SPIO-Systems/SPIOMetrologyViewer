"""Confocal height maps (ZaberControl files) and full stack layer thicknesses per device."""
import math
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook

from spiometrologyviewer import confocal as c

# The 33-point snake sequence of ZaberControl (examples/17013_2_SnakeSequence.xlsx), as in its files
ROWS = {58: [39, 52.5, 66], 69: [79.5, 66, 52.5, 39, 25.5], 80: [25.5, 39, 52.5, 66, 79.5],
        91: [93, 79.5, 66, 52.5, 39, 25.5, 12], 102: [25.5, 39, 52.5, 66, 79.5],
        113: [79.5, 66, 52.5, 39, 25.5], 124: [39, 52.5, 66]}
POINTS = [(x, y) for y, xs in ROWS.items() for x in xs]
# The device position map of 17013_2 (DevicePositionMap.xlsx): the same grid, shifted by (-12, -58)
POSITIONS = dict(enumerate(sorted([(x - 12, y - 58) for x, y in POINTS], key=lambda p: (p[1], 0)), start=1))
OFFSET = (-12.0, -58.0)


def write_points(path, headers, rows):
    wb = Workbook()
    ws = wb.active
    ws.title = "Points"
    ws.append(headers)
    for r in rows:
        ws.append(r)
    wb.create_sheet("Fit").append(["Slope X (um/mm)", 0.0])
    wb.save(path)


# ------------------------------------------------------------------ names

def test_parse_name_template():
    f = c.parse_name("17013_2_T4_12 2026-12-01 11_03_36 thickness.xlsx")
    assert (f.name, f.quantity, f.template, f.plate) == ("17013_2_T4_12", "thickness", True, "P4")
    assert f.time == datetime(2026, 12, 1, 11, 3, 36)
    assert "X mirrored" in f.label


def test_parse_name_wafer_and_old_format():
    f = c.parse_name("17013_2_P2_08 2026-12-02 09_00_00 height.xlsx")
    assert (f.name, f.quantity, f.template, f.plate) == ("17013_2_P2_08", "height", False, "P2")
    old = c.parse_name("17013_2_P3_19_20261130_142501_pass2.xlsx")
    assert (old.name, old.plate, old.time) == ("17013_2_P3_19", "P3", datetime(2026, 11, 30, 14, 25, 1))
    assert c.parse_name("Wafer 2026-12-02 09_00_00 height.xlsx").plate is None


def test_find_files_newest_first(tmp_path):
    for name in ["A_P1_01 2026-12-01 10_00_00 height.xlsx", "A_P1_01 2026-12-02 10_00_00 height.xlsx",
                 "~$A_P1_01 2026-12-03 10_00_00 height.xlsx"]:
        (tmp_path / name).write_bytes(b"")
    files = c.find_files(tmp_path)
    assert [f.time.day for f in files] == [2, 1]
    assert c.find_files(tmp_path / "missing") == [] and c.find_files(None) == []


# ------------------------------------------------------------------ points

def test_load_points_thickness_only(tmp_path):
    p = tmp_path / "X_T4_01 2026-12-01 11_03_36 thickness.xlsx"
    write_points(p, ["X (mm)", "Y (mm)", "Thickness (um)", "Thickness std (um)", "Valid samples", "Intensity (%)"],
                 [(39, 58, 416.6, 0.59, 100, 30.5), (52.5, 58, None, None, 0, 1.0)])
    df = c.load_points(p)
    assert list(df.columns) == ["x", "y", "value", "std", "n_valid", "intensity"]
    assert df.loc[0, "value"] == pytest.approx(416.6) and df.loc[0, "std"] == pytest.approx(0.59)
    assert df.loc[0, "n_valid"] == 100 and math.isnan(df.loc[1, "value"])


def test_load_points_height_and_thickness(tmp_path):
    p = tmp_path / "X_P2_01 2026-12-01 11_03_36 height.xlsx"
    write_points(p, ["X (mm)", "Y (mm)", "Height (um)", "Std (um)", "Valid samples", "Intensity (%)",
                     "Thickness (um)", "Thickness std (um)", "Valid thickness samples"],
                 [(39, 58, 10.0, 0.1, 50, 20, 400.0, 0.5, 40)])
    h = c.load_points(p)
    t = c.load_points(p, "thickness")
    assert (h.loc[0, "value"], h.loc[0, "std"], h.loc[0, "n_valid"]) == (10.0, 0.1, 50)
    assert (t.loc[0, "value"], t.loc[0, "std"], t.loc[0, "n_valid"]) == (400.0, 0.5, 40)


# ------------------------------------------------------------------ fit

def test_plane_tilt_and_range():
    x, y = np.array(POINTS, dtype=float).T
    z = 400 + 0.2 * x - 0.1 * y
    a = c.analyse(x, y, z, degree=2)
    assert (a.p, a.q) == (pytest.approx(0.2), pytest.approx(-0.1))
    assert a.b_deg == pytest.approx(math.degrees(math.atan(0.2e-3)))
    assert a.a_deg == pytest.approx(math.degrees(math.atan(-0.1e-3)))
    assert a.range == pytest.approx(z.max() - z.min())
    assert c.analyse(x, y, z, 2, subtract_plane=True).range == pytest.approx(0, abs=1e-9)
    assert a.fit.rms == pytest.approx(0, abs=1e-9) and a.n == 33


def test_fit_degree_limited_by_points_and_nans_ignored():
    x, y = np.array(POINTS[:6], dtype=float).T
    z = x * 0 + 1.0
    z[0] = np.nan                        # 5 valid points: at most degree 1 (3 terms; degree 2 needs 6)
    assert c.analyse(x, y, z, degree=4).fit.degree == 1
    gx, gy, gz = c.surface_grid(x, y, z, c.fit_poly(x, y, z, 1), n=10)
    assert gz.shape == (10, 10) and np.isnan(gz).any() and np.isfinite(gz).any()


# ------------------------------------------------------------------ devices

def test_assign_devices_wafer_and_template():
    df = pd.DataFrame(POINTS, columns=["x", "y"])
    d = c.assign_devices(df, POSITIONS, OFFSET)
    assert sorted(d["device"].astype(int)) == list(range(1, 34))
    first = d.iloc[0]   # (39, 58): leftmost of the first row, device 1
    assert (first["xd"], first["yd"], first["device"]) == (27, 0, 1)
    m = c.assign_devices(df, POSITIONS, OFFSET, mirror_x=True)   # template: X mirrored back
    assert m.iloc[0]["xd"] == 54 and m.iloc[0]["device"] == 3
    assert sorted(m["device"].astype(int)) == list(range(1, 34))


def test_assign_devices_far_points_unassigned():
    df = pd.DataFrame([(39.0, 58.0), (45.0, 58.0)], columns=["x", "y"])
    d = c.assign_devices(df, POSITIONS, OFFSET)
    assert d["device"].iloc[0] == 1 and math.isnan(d["device"].iloc[1])
    assert c.device_values(d.assign(value=[5.0, 6.0])) == {1: 5.0}


# ------------------------------------------------------------------ layers and stacks

LAYERS = ["P1_Glass", "P1P2_Glue", "P2_Polymer", "P2_Glass", "P2P3_Glue", "P3_Glass", "P3_Polymer+P3P4_Glue",
          "P4_Polymer", "P4_Glass", "P4P5_Glue", "P5_Glass", "P5P6_Glue", "P6_Glass"]


@pytest.mark.parametrize("plate, expect", [
    ("P1", ["P1_Glass", "P1P2_Glue"]),
    ("P2", ["P1P2_Glue", "P2_Polymer", "P2_Glass", "P2P3_Glue"]),
    ("P3", ["P2P3_Glue", "P3_Glass", "P3_Polymer+P3P4_Glue"]),
    ("P4", ["P3_Polymer+P3P4_Glue", "P4_Polymer", "P4_Glass", "P4P5_Glue"]),
    ("P5", ["P4P5_Glue", "P5_Glass", "P5P6_Glue"]),
    ("Full Stack", []),
])
def test_layers_of_plate(plate, expect):
    assert c.layers_of_plate(plate, LAYERS) == expect


def test_layer_table_px_and_um(tmp_path):
    rows = [{"image": "17013_2_FS02_001_G001", "um_per_px": None, "stack_px": 100.0, "P1_Glass_px": 80.0,
             "P1_Glass_method": "glass", "P1P2_Glue_px": 20.0},
            {"image": "17013_2_FS02_002_G001", "um_per_px": None, "stack_px": 110.0, "P1_Glass_px": 85.0,
             "P1_Glass_method": "glass", "P1P2_Glue_px": 25.0}]
    pd.DataFrame(rows).to_csv(tmp_path / "results.csv", index=False)
    t, unit = c.layer_table(tmp_path)
    assert unit == "px" and list(t.columns) == ["P1_Glass", "P1P2_Glue", c.TOTAL]
    assert t.loc[2, "P1P2_Glue"] == 25.0 and t.loc[1, c.TOTAL] == 100.0
    for r in rows:
        r.update(um_per_px=0.5, stack_um=r["stack_px"] / 2, P1_Glass_um=r["P1_Glass_px"] / 2,
                 P1P2_Glue_um=r["P1P2_Glue_px"] / 2)
    pd.DataFrame(rows).to_csv(tmp_path / "results.csv", index=False)
    t, unit = c.layer_table(tmp_path)
    assert unit == "um" and t.loc[1, "P1_Glass"] == 40.0 and t.loc[2, c.TOTAL] == 55.0


STACKS = pd.DataFrame([
    ("17013_2_FS01_P12", "17013_2_P1_00", "17013_2_P2_17", "17013_2_FS01_P1234"),
    ("17013_2_FS01_P34", "17013_2_P3_19", "17013_2_P4_21", "17013_2_FS01_P1234"),
    ("17013_2_FS01_P1234", "17013_2_FS01_P12", "17013_2_FS01_P34", "17013_2_FS01_P12345"),
    ("17013_2_FS01_P12345", "17013_2_FS01_P1234", "17013_2_P5_07", ""),
    ("17013_2_FS03_P12", "17013_2_P1_09", "17013_2_P2_30", ""),
], columns=["stack", "item_a", "item_b", "parent"])


def test_stack_of_wafer():
    assert c.stack_of_wafer("17013_2_P4_21", STACKS) == ("17013_2_FS01", "17013_2_FS01_P34")
    assert c.stack_of_wafer("17013_2_P5_07", STACKS) == ("17013_2_FS01", "17013_2_FS01_P12345")
    assert c.stack_of_wafer("P1_00", STACKS) == ("17013_2_FS01", "17013_2_FS01_P12")   # without the prefix
    assert c.stack_of_wafer("17013_2_P2_30", STACKS) == ("17013_2_FS03", "17013_2_FS03_P12")
    assert c.stack_of_wafer("17013_2_P2_99", STACKS) == (None, None)
    assert c.stack_of_wafer("17013_2_P2_17", None) == (None, None)


def test_plate_wafers_merges_sources():
    files = [c.parse_name("17013_2_P1_00 2026-12-01 10_00_00 height.xlsx"),
             c.parse_name("17013_2_T1_01 2026-12-01 10_00_00 height.xlsx")]
    wafers = pd.DataFrame({"wafer": ["P1_00", "P1_03", "17013_2_P2_05"], "plate": ["P1", "P1", "P2"]})
    assert c.plate_wafers("P1", files, wafers, STACKS) == ["17013_2_P1_00", "17013_2_P1_09", "P1_03"]

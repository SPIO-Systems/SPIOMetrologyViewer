"""Spectrometer results joined to the plate metrology (performance.py), on a small made-up project:
two characterized units of stack FS01 (made of P1_00 and P4_21) and one of FS02 (not in the inventory,
but with Full Stack results under its own name)."""
import json

import numpy as np
import pandas as pd
import pytest

from spiometrologyviewer import measurements, performance

STACKS = pd.DataFrame([
    {"stack": "X_FS01_P14", "item_a": "X_P1_00", "item_b": "X_P4_21", "parent": "", "good_devices": "6",
     "defective_devices": "19"},
    {"stack": "X_FS09_P14", "item_a": "X_P1_03", "item_b": "X_P4_26", "parent": "", "good_devices": "",
     "defective_devices": ""},
]).astype(str)
NO_SPECTROMETERS = pd.DataFrame(columns=performance.inventory.SPECTROMETER_COLUMNS)
WAFERS = pd.DataFrame([{"wafer": w, "plate": w.split("_")[1]} for w in ("X_P1_00", "X_P1_03", "X_P4_21", "X_P4_26")])


def write_results(folder, uid, session, analysis, fwhm_max, snr_at=700.0, notch=None):
    """A results.json as the spectrometer app writes it (only the parts read here)."""
    d = folder / uid.rsplit("_", 1)[0] / uid / "characterization" / f"{uid}_{session}" / f"analysis_{analysis}"
    d.mkdir(parents=True)
    data = {"kind": performance.KIND, "spectrometer_id": uid, "sensor_id": "S", "finished_at": analysis,
            "accuracy_nm": {"mean": 0.06, "std": 0.03, "min": 0.01, "max": 0.09},
            "fwhm_nm": {"mean": 10.7, "std": 1.9, "max": 13.9},             # not the one used
            "fwhm_fit_nm": {"mean": 9.5, "std": 0.4, "max": fwhm_max},
            "repeatability_nm": {"mean": 0.007, "max": 0.0075},
            "pixel_distance_nm": {"min": 0.526, "max": 0.555},
            "straylight": {"max_percent": 0.063, "max_corrected_percent": 0.026},
            "notch": {"absorbance_max": notch, "absorbance_max_corrected": float("inf")},
            "snr": {"max": 1500.0, "at_nm": 1049.0, "at": snr_at},
            "checks": [{"name": "fwhm_max_nm", "value": fwhm_max, "limit": 10.0, "passed": fwhm_max <= 10.0},
                       {"name": "snr_at_nm_min", "value": snr_at, "limit": 30.0, "passed": snr_at >= 30.0},
                       {"name": "srm_976_nm", "value": 0.08, "limit": 0.6, "passed": True}]}
    (d / "results.json").write_text(json.dumps(data), encoding="utf-8")   # writes Infinity like the app does


def results_csv(folder, wafer, rows):
    folder = folder / wafer
    folder.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(folder / "results.csv", index=False)


@pytest.fixture
def project(tmp_path):
    spec = tmp_path / "spectrometer"
    # U06: an older analysis (must lose) and a newer one; U19 failing two specs; FS02 unit U03
    write_results(spec, "X_FS01_U06DG", "20261101-100000", "20261101-120000", 99.0)
    write_results(spec, "X_FS01_U06DG", "20261101-100000", "20261102-120000", 9.3, notch=1.7)
    write_results(spec, "X_FS01_U19DG", "20261103-100000", "20261103-120000", 10.5, snr_at=20.0,
                  notch=float("inf"))
    write_results(spec, "X_FS02_U03DG", "20261104-100000", "20261104-120000", 9.0)

    out = tmp_path / "output"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "p1.yaml").write_text("analysis: p1_aperture\n")
    (tmp_path / "configs" / "p4.yaml").write_text("analysis: lens3d\n")
    (tmp_path / "configs" / "fs.yaml").write_text("analysis: full_stack\n")
    results_csv(out / "P1", "X_P1_00", [{"image": f"X_P1_00_{d:03d}_G001", "width_um": 190 + d} for d in (6, 19)])
    results_csv(out / "P1", "X_P1_03", [{"image": "X_P1_03_006_G001", "width_um": 500.0}])   # other stack
    results_csv(out / "P4", "X_P4_21", [{"image": f"X_P4_21_{d:03d}_G001", "roc_dev_pct": d / 10} for d in (6, 19)])
    results_csv(out / "FS", "X_FS02", [{"image": "X_FS02_003_G001", "P2_Polymer_px": 172.0}])

    def m(plate, name, cfg, output):
        return measurements.Measurement(plate, name, f"{plate}/*", tmp_path / "configs" / cfg,
                                        tmp_path / "tol" / f"{cfg}", out / output,
                                        tmp_path / "DevicePositionMap.xlsx", tmp_path)
    plates = {"P1": [m("P1", "Aperture", "p1.yaml", "P1")], "P4": [m("P4", "3D profile", "p4.yaml", "P4")],
              "Full Stack": [m("Full Stack", "Layer thicknesses", "fs.yaml", "FS")]}
    return spec, plates


def test_newest_analysis_and_ids(project):
    spec, _ = project
    units, specs = performance.load_spectrometers(spec)
    u = units.set_index("spectrometer_id")
    assert list(u.index) == ["X_FS01_U06DG", "X_FS01_U19DG", "X_FS02_U03DG"]
    assert u.loc["X_FS01_U06DG", "spec:fwhm_max_nm"] == 9.3            # newest analysis, not the 99
    assert u.loc["X_FS01_U06DG", "stack"] == "X_FS01" and u.loc["X_FS01_U06DG", "unit"] == 6
    assert u.loc["X_FS01_U19DG", performance.FAILED] == 2
    assert list(specs) == [s[0] for s in performance.SPECS]


def test_spec_sources(project):
    spec, _ = project
    units, specs = performance.load_spectrometers(spec)
    u = units.set_index("spectrometer_id").loc["X_FS01_U06DG"]
    assert u["spec:fwhm_mean_nm"] == 9.5 and u["spec:fwhm_std_nm"] == 0.4      # the fitted widths
    assert u["spec:accuracy_std_nm"] == 0.03 and u["spec:accuracy_max_nm"] == 0.09
    assert u["spec:repeatability_mean_nm"] == 0.007
    assert u["spec:pixel_distance_min_nm"] == 0.526 and u["spec:pixel_distance_max_nm"] == 0.555
    assert u["spec:straylight_max_percent"] == 0.063
    assert u["spec:notch_absorbance_max"] == 1.7
    assert u["spec:snr_max"] == 1500.0 and u["spec:snr_1050"] == 700.0
    assert u["spec:srm_976_nm"] == 0.08 and u["check:srm_976_nm"] == 0.08
    assert specs["fwhm_max_nm"].limit == 10.0 and specs["snr_1050"].limit == 30.0
    assert specs["snr_1050"].higher_is_better and specs["notch_absorbance_max"].higher_is_better
    assert specs["accuracy_mean_nm"].limit is None
    # pass / fail in the spec's direction; no limit: None; infinite: NaN
    u19 = units.set_index("spectrometer_id").loc["X_FS01_U19DG"]
    assert not performance.is_failed(u["passed:fwhm_max_nm"]) and performance.is_failed(u19["passed:fwhm_max_nm"])
    assert not performance.is_failed(u["passed:snr_1050"]) and performance.is_failed(u19["passed:snr_1050"])
    assert u["passed:accuracy_mean_nm"] is None
    assert np.isnan(u19["spec:notch_absorbance_max"])
    assert np.isnan(units.set_index("spectrometer_id").loc["X_FS02_U03DG", "spec:notch_absorbance_max"])


def test_lineage():
    link = performance.lineage("X_FS01", WAFERS, STACKS)
    assert link["wafers"] == {"P1": "X_P1_00", "P4": "X_P4_21"}
    assert link["good"] == {6} and link["defective"] == {19}
    assert performance.lineage("X_FS02", WAFERS, STACKS) is None


def test_join(project):
    spec, plates = project
    d = performance.load(spec, performance.project_mod.SPECTROMETER_ID, plates, WAFERS, STACKS,
                         spectrometers=NO_SPECTROMETERS)
    t = d.table.set_index("spectrometer_id")
    width = "P1/Aperture: width_um"   # a results column without tolerances
    assert t.loc["X_FS01_U19DG", width] == 209
    assert d.params[width].metric is None and d.params["P4/3D profile: |R deviation from nominal| [%]"].metric
    # each unit gets its own device on the wafer of its stack (not the other stack's P1_03)
    assert t.loc["X_FS01_U06DG", "wafer:P1"] == "X_P1_00"
    assert t.loc["X_FS01_U19DG", "P4/3D profile: roc_dev_pct (signed)"] == pytest.approx(1.9)
    assert t.loc["X_FS01_U06DG", "P4/3D profile: roc_dev_pct (signed)"] == pytest.approx(0.6)
    assert pd.notna(t.loc["X_FS01_U06DG", width])
    assert t.loc["X_FS01_U06DG", "inventory"] == "good" and t.loc["X_FS01_U19DG", "inventory"] == "defective"
    # FS02: no plates, but its Full Stack results are found under its own name
    assert not t.loc["X_FS02_U03DG", "linked"]
    assert t.loc["X_FS02_U03DG", "Full Stack/Layer thicknesses: P2_Polymer [px]"] == 172.0
    assert np.isnan(t.loc["X_FS02_U03DG", width])
    assert any("X_FS02" in n for n in d.notes)


def test_correlations():
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [5, 4, 3, 2, 1], "c": [1, 1, 1, 1, 1],
                       "d": [1, 2, np.nan, np.nan, np.nan], "spec:y": [1, 4, 9, 16, 25]})
    rho, n = performance.correlations(df, ["a", "b", "c", "d"], ["spec:y"], min_n=3)
    assert rho.loc["a", "spec:y"] == pytest.approx(1.0)      # monotone, not linear: still 1
    assert rho.loc["b", "spec:y"] == pytest.approx(-1.0)
    assert np.isnan(rho.loc["c", "spec:y"])                  # constant
    assert np.isnan(rho.loc["d", "spec:y"]) and n.loc["d", "spec:y"] == 2   # too few units
    # the same as pandas' Spearman on a messier set
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.normal(size=(9, 4)), columns=list("pqrs"))
    x.iloc[0, 1] = np.nan
    x["spec:z"] = rng.normal(size=9)
    rho, _ = performance.correlations(x, list("pqrs"), ["spec:z"], min_n=3)
    for c in "pqrs":
        assert rho.loc[c, "spec:z"] == pytest.approx(x[c].corr(x["spec:z"], method="spearman"))


def test_newest_or_delivered(project):
    spec, plates = project
    sp = pd.DataFrame([{"stack": "X_FS01", "unit": "6", "delivered_analysis": "analysis_20261101-120000",
                        "focus_contact_um": "178"},
                       {"stack": "X_FS01", "unit": "19", "delivered_analysis": "", "focus_contact_um": "298"},
                       {"stack": "X_FS02", "unit": "3", "delivered_analysis": "analysis_gone", "focus_contact_um": "--"}],
                      ).reindex(columns=performance.inventory.SPECTROMETER_COLUMNS).fillna("")
    newest = performance.load(spec, performance.project_mod.SPECTROMETER_ID, plates, WAFERS, STACKS,
                              spectrometers=sp).table.set_index("spectrometer_id")
    deliv = performance.load(spec, performance.project_mod.SPECTROMETER_ID, plates, WAFERS, STACKS,
                             mode=performance.DELIVERED, spectrometers=sp)
    t = deliv.table.set_index("spectrometer_id")
    assert newest.loc["X_FS01_U06DG", "spec:fwhm_max_nm"] == 9.3
    assert t.loc["X_FS01_U06DG", "spec:fwhm_max_nm"] == 99.0              # the older, delivered analysis
    assert t.loc["X_FS01_U06DG", "analysis_used"] == "delivered: analysis_20261101-120000"
    assert t.loc["X_FS01_U19DG", "analysis_used"].startswith("newest (not delivered)")
    assert t.loc["X_FS02_U03DG", "analysis_used"].startswith("newest (analysis_gone not found)")
    # focus-to-contact distance: a parameter and a spec, not correlated with itself
    assert t.loc["X_FS01_U19DG", performance.FOCUS_PARAM] == 298
    assert t.loc["X_FS01_U19DG", "spec:" + performance.FOCUS] == 298
    assert np.isnan(t.loc["X_FS02_U03DG", performance.FOCUS_PARAM])        # "--"
    assert deliv.specs[performance.FOCUS].higher_is_better is None
    rho, _ = deliv.correlations(min_n=2)
    assert np.isnan(rho.loc[performance.FOCUS_PARAM, "spec:" + performance.FOCUS])


def test_read_ods(tmp_path):
    """A small .ods like the overview: heading row, unit rows, a Mean row, repeated empty cells."""
    import zipfile
    from spiometrologyviewer import inventory
    def cell(t, rep=1):
        r = f' table:number-columns-repeated="{rep}"' if rep > 1 else ""
        return f"<table:table-cell{r}><text:p>{t}</text:p></table:table-cell>" if t else f"<table:table-cell{r}/>"
    def row(*cells):
        return "<table:table-row>" + "".join(cells) + "</table:table-row>"
    sheet = ('<table:table table:name="X_FS01">'
             + row(cell("", 1), cell("Unit"), cell("Punctured?"), cell("Focus FWHM in air [px]"),
                   cell("Focus-to-contact distance [µm]"), cell("Notes"), cell("Glued?"))
             + row(cell(""), cell("6"), cell("No"), cell("17,77"), cell("178"), cell("line 1</text:p><text:p>line 2"),
                   cell("Yes (FOSS!)"), cell("", 1000))
             + row(cell(""), cell("7"), cell("Yes"), cell("--"), cell("--"))
             + row(cell(""), cell("Mean"), cell(""), cell("17.7"))
             + "</table:table>")
    xml = ('<?xml version="1.0" encoding="UTF-8"?><office:document-content '
           'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
           'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
           'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:spreadsheet>'
           + sheet + "</office:spreadsheet></office:body></office:document-content>")
    path = tmp_path / "overview.ods"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("content.xml", xml)
    rows = inventory.read_ods(path)
    assert set(rows) == {("X_FS01", 6), ("X_FS01", 7)}
    u6 = rows[("X_FS01", 6)]
    assert u6["focus_contact_um"] == "178" and inventory.number(u6["focus_fwhm_air_px"]) == 17.77
    assert u6["notes"] == "line 1 / line 2" and u6["glued"] == "Yes (FOSS!)"
    # import fills only empty fields; delivered from a calibration package
    csv = tmp_path / "spectrometers.csv"
    inventory.set_spectrometer("X_FS01", 6, user="t", path=csv, location_status="At FOSS", focus_contact_um="180")
    assert inventory.import_ods(path, user="t", path=csv) == 2
    df = inventory.load_spectrometers(csv).set_index(["stack", "unit"])
    assert df.loc[("X_FS01", "6"), "focus_contact_um"] == "180"           # kept
    assert df.loc[("X_FS01", "6"), "punctured"] == "No"                   # filled
    cal = tmp_path / "cal" / "X_FS01_U07DG"
    (cal / "analysis_20261125-100000").mkdir(parents=True)
    (cal / "analysis_20261126-100000").mkdir()
    assert inventory.import_delivered(tmp_path / "cal", user="t", path=csv) == 1
    df = inventory.load_spectrometers(csv).set_index(["stack", "unit"])
    assert df.loc[("X_FS01", "7"), "delivered_analysis"] == "analysis_20261126-100000"
    assert df.loc[("X_FS01", "7"), "location_status"] == "Shipped to FOSS"
    assert list(df.index.get_level_values("unit")) == ["6", "7"]

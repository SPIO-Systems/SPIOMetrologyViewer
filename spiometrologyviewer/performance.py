"""Optical performance of the finished spectrometers against the metrology of the plates they are made of.

The SPIO Spectrometer App characterizes a finished unit and writes, per analysis run,
<ID>/characterization/<ID>_<time>/analysis_<time>/results.json with its checks (accuracy, FWHM, stray
light, SNR, ...: value, limit, passed). Of each unit, the newest analysis counts, or (mode DELIVERED) the
one delivered to the customer, as picked in the Inventory's Spectrometers tab (see pick).

A unit's ID (17013_2_FS01_U06DG) names its full stack and unit (project.yaml `spectrometer: id_pattern`).
The unit is device n on every plate of the stack; the plates come from inventory/stacks.csv (the
stack's top-level row, e.g. 17013_2_FS01_P12345, followed down to its wafers). Results of a
measurement type kept under the stack's own name (Full Stack layer thicknesses: 17013_2_FS01) are
used directly, so those are there even without the stack in the inventory.

load() joins it all to one row per unit: the spec values (columns "spec:<check>") and every metrology
parameter ("<plate>/<type>: <parameter>"). Data.correlations() gives the Spearman rank correlation of
each parameter with each spec over the units that have both. With a handful of units this only points
at what to look at; it is not a model.

    python -m spiometrologyviewer.performance [--data FOLDER] [--csv joined.csv] [--spec fwhm_max_nm]
"""
import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import inventory, measurements, project as project_mod, wafer, workspace

SPEC = "spec:"       # column prefix of a spec value
PASSED = "passed:"   # column prefix of its pass / fail (True / False / None without a limit)
KIND = "characterization_analysis"

CHECK = "check:"     # column prefix of a raw check value from results.json (for the CSV export only)

# The specs the Performance tab evaluates: (name, label, unit, higher is better, where in results.json
# (keys, or "check:<name>" for a check's value), the check whose limit applies or None). FWHM: the fitted
# line widths, the ones the resolution check uses.
SPECS = [
    ("accuracy_mean_nm", "Wavelength accuracy mean", "nm", False, ("accuracy_nm", "mean"), None),
    ("accuracy_std_nm", "Wavelength accuracy std", "nm", False, ("accuracy_nm", "std"), None),
    ("accuracy_max_nm", "Wavelength accuracy worst", "nm", False, ("accuracy_nm", "max"), "accuracy_max_nm"),
    ("repeatability_mean_nm", "Wavelength repeatability mean", "nm", False, ("repeatability_nm", "mean"),
     "repeatability_max_nm"),
    ("fwhm_mean_nm", "Resolution FWHM mean", "nm", False, ("fwhm_fit_nm", "mean"), None),
    ("fwhm_std_nm", "Resolution FWHM std", "nm", False, ("fwhm_fit_nm", "std"), None),
    ("fwhm_max_nm", "Resolution FWHM worst", "nm", False, ("fwhm_fit_nm", "max"), "fwhm_max_nm"),
    ("straylight_max_percent", "Stray light uncorrected max", "%", False, ("straylight", "max_percent"), None),
    ("notch_absorbance_max", "Notch filter absorbance max (uncorrected)", "", True, ("notch", "absorbance_max"),
     None),
    ("snr_max", "SNR at max", "", True, ("snr", "max"), "snr_max_min"),
    ("snr_1050", "SNR at 1050 nm", "", True, ("snr", "at"), "snr_at_nm_min"),
    ("srm_976_nm", "SRM 2065 976 nm error", "nm", False, "check:srm_976_nm", "srm_976_nm"),
    ("pixel_distance_max_nm", "Measurement points max", "nm/px", False, ("pixel_distance_nm", "max"),
     "pixel_distance_max_nm"),
    ("pixel_distance_min_nm", "Measurement points min", "nm/px", False, ("pixel_distance_nm", "min"), None),
]
FAILED = "checks_failed"   # number of checks with passed = False
TEXT_COLUMNS = ["spectrometer_id", "stack", "unit", "linked", "inventory", "sensor_id", "finished_at",
                "analysis", "analysis_used", FAILED]


@dataclass
class Spec:
    name: str              # in SPECS
    label: str
    unit: str = ""
    limit: float = None    # of the newest unit that has one
    higher_is_better: bool = False   # None: neither (a quantity to look at, not a performance)

    @property
    def column(self):
        return SPEC + self.name

    @property
    def title(self):
        better = "no direction" if self.higher_is_better is None else \
            f"{'higher' if self.higher_is_better else 'lower'} is better"
        return f"{self.label} [{self.unit}] ({better})" if self.unit else f"{self.label} ({better})"


@dataclass
class Parameter:
    column: str            # in Data.table
    measurement: str       # "P4/3D profile"
    plate: str
    label: str             # the parameter's own label
    metric: object = None  # wafer.Metric with tolerances, or None
    spec: str = None       # the spec this parameter is the same quantity as (not correlated with it)


@dataclass
class Data:
    table: pd.DataFrame                                  # one row per unit
    specs: dict = field(default_factory=dict)            # check name -> Spec
    params: dict = field(default_factory=dict)           # column -> Parameter
    notes: list = field(default_factory=list)            # what couldn't be linked, for the user

    def spec_columns(self):
        return [s.column for s in self.specs.values() if self.table[s.column].notna().any()]

    def correlations(self, columns=None, min_n=3, units=None):
        """(rho, n): Spearman rank correlation of each parameter (rows) with each spec (columns) over the
        units that have both, and that number of units. NaN with fewer than `min_n` units or a constant
        side. `units`: the spectrometer IDs to use (default all)."""
        columns = list(self.params) if columns is None else list(columns)
        df = self.table if units is None else self.table[self.table["spectrometer_id"].isin(units)]
        rho, n = correlations(df, columns, self.spec_columns(), min_n)
        for c in columns:   # a quantity that is both a parameter and a spec: not with itself
            same = getattr(self.params.get(c), "spec", None)
            if same and SPEC + same in rho:
                rho.loc[c, SPEC + same] = np.nan
        return rho, n


def correlations(df, columns, specs, min_n=3):
    """See Data.correlations; `columns` and `specs` are columns of `df`."""
    x = df[columns].apply(pd.to_numeric, errors="coerce").astype(float)
    y = df[specs].apply(pd.to_numeric, errors="coerce").astype(float)
    n = pd.DataFrame(x.notna().astype(int).T.to_numpy() @ y.notna().astype(int).to_numpy(),
                     index=columns, columns=specs)
    rho = pd.DataFrame(np.nan, index=columns, columns=specs)
    present = x.notna()
    for s in specs:
        ys = y[s]
        # columns with data for the same units share the rows: rank and correlate them in one go
        masks = present & ys.notna().to_numpy()[:, None]
        groups = {}
        for c in columns:
            groups.setdefault(tuple(masks[c]), []).append(c)
        for mask, cols in groups.items():
            sel = np.array(mask, bool)
            if sel.sum() < max(min_n, 2):
                continue
            xr = x.loc[sel, cols].rank().to_numpy()
            yr = ys[sel].rank().to_numpy()
            xc, yc = xr - xr.mean(axis=0), yr - yr.mean()
            den = np.sqrt((xc ** 2).sum(axis=0) * (yc ** 2).sum())
            with np.errstate(invalid="ignore", divide="ignore"):
                r = (xc * yc[:, None]).sum(axis=0) / den
            rho.loc[cols, s] = np.where(den > 0, r, np.nan)   # a constant side has no correlation
    return rho, n


# ------------------------------------------------------------------ spectrometer results

def _number(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    return v if math.isfinite(v) else np.nan


def _results_files(folder):
    """Every results.json below `folder`. A session folder (one with analysis_* subfolders) is entered only
    through those: its raw frames (thousands of files, slow to list on a network drive) are skipped."""
    import os
    todo = [str(folder)]
    while todo:
        d = todo.pop()
        try:
            with os.scandir(d) as it:
                entries = list(it)
        except OSError:
            continue
        subdirs = [e for e in entries if e.is_dir(follow_symlinks=False) and e.name != "_discarded"]
        analyses = [e for e in subdirs if e.name.startswith("analysis_")]
        if any(e.name == "results.json" and e.is_file() for e in entries):
            yield Path(d) / "results.json"
        todo.extend(e.path for e in (analyses or subdirs))


def all_results(folder):
    """{spectrometer_id: [(results.json path, its contents), ...]}: every analysis of each unit below
    `folder`, oldest first (sessions, then analyses, by their timestamped folder names, as the
    spectrometer app sorts them)."""
    found = {}
    for path in _results_files(folder):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))   # json reads the Infinity it writes
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or data.get("kind") != KIND or not data.get("spectrometer_id"):
            continue
        uid = str(data["spectrometer_id"]).strip()
        found.setdefault(uid, []).append(((path.parent.parent.name, path.parent.name), path, data))
    return {uid: [(path, data) for _, path, data in sorted(found[uid], key=lambda t: t[0])]
            for uid in sorted(found)}


NEWEST, DELIVERED = "Newest", "Delivered"
MODES = [NEWEST, DELIVERED]


def pick(analyses, mode=NEWEST, delivered=None):
    """{spectrometer_id: (path, data, how)} from all_results(): the newest analysis, or with mode DELIVERED
    the one whose folder is `delivered[id]` (an analysis_<time> name). `how`: "newest", "delivered" or
    "newest (not delivered)" (none set, or the delivered one isn't in the folder)."""
    chosen = {}
    for uid, runs in analyses.items():
        path, data = runs[-1]
        how = "newest"
        if mode == DELIVERED:
            name = (delivered or {}).get(uid)
            match = [(p, d) for p, d in runs if p.parent.name == name] if name else []
            if match:
                (path, data), how = match[-1], "delivered"
            else:
                how = "newest (not delivered)" if not name else f"newest ({name} not found)"
        chosen[uid] = (path, data, how)
    return chosen


def find_results(folder):
    """{spectrometer_id: (results.json path, its contents)}: the newest analysis of each unit."""
    best = {}
    for path in _results_files(folder):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))   # json reads the Infinity it writes
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or data.get("kind") != KIND or not data.get("spectrometer_id"):
            continue
        uid = str(data["spectrometer_id"]).strip()
        key = (path.parent.parent.name, path.parent.name)   # (session, analysis)
        if uid not in best or key > best[uid][0]:
            best[uid] = (key, path, data)
    return {uid: (path, data) for uid, (_, path, data) in sorted(best.items())}


def _value(data, checks, source):
    """A number from results.json: a check's value ("check:<name>") or the value at a path of keys."""
    if isinstance(source, str) and source.startswith(CHECK):
        return _number((checks.get(source[len(CHECK):]) or {}).get("value"))
    v = data
    for k in source:
        v = v.get(k) if isinstance(v, dict) else None
    return _number(v)


def passed(value, limit, higher_is_better):
    """True / False against the limit (in the spec's direction), None without a value or limit."""
    if limit is None or value is None or not np.isfinite(value):
        return None
    return bool(value >= limit if higher_is_better else value <= limit)


def is_failed(v):
    """A passed:<name> value (True / False, numpy bools, None or NaN) says failed."""
    return isinstance(v, (bool, np.bool_)) and not v


def load_spectrometers(folder, id_pattern=project_mod.SPECTROMETER_ID, mode=NEWEST, delivered=None):
    """(one row per unit, {name: Spec} of SPECS). Rows: spectrometer_id, stack, unit (None if the ID doesn't
    match `id_pattern`), sensor_id, finished_at, analysis (folder), checks_failed, spec:<name> and passed:<name>
    per spec, and check:<name> per check in results.json (every check's value, for the export).
    `mode` and `delivered`: which analysis of a unit (see pick); the row says which in `analysis_used`."""
    rows = []
    specs = {n: Spec(n, label, unit, None, higher) for n, label, unit, higher, _, _ in SPECS}
    pattern = re.compile(id_pattern, re.IGNORECASE)
    for uid, (path, data, how) in pick(all_results(folder), mode, delivered).items():
        m = pattern.search(uid)
        stack = m.group("stack") if m else None
        unit = int(m.group("unit")) if m else None
        row = {"spectrometer_id": uid, "stack": stack, "unit": unit, "sensor_id": data.get("sensor_id", ""),
               "finished_at": data.get("finished_at", ""), "analysis": str(path.parent),
               "analysis_used": f"{how}: {path.parent.name}"}
        checks = {str(c.get("name")): c for c in data.get("checks") or [] if isinstance(c, dict)}
        row[FAILED] = sum(c.get("passed") is False for c in checks.values())
        for name, _, _, higher, source, limit_check in SPECS:
            row[SPEC + name] = _value(data, checks, source)
            limit = _number((checks.get(limit_check) or {}).get("limit")) if limit_check else np.nan
            if np.isfinite(limit):
                specs[name].limit = limit   # the newest units come last: their limit wins
            row[PASSED + name] = passed(row[SPEC + name], limit if np.isfinite(limit) else None, higher)
        for name, c in checks.items():
            row[CHECK + name] = _number(c.get("value"))
        rows.append(row)
    df = pd.DataFrame(rows)
    for s in specs.values():   # every column there, even without any unit
        for col in (s.column, PASSED + s.name):
            if col not in df:
                df[col] = np.nan
    return df, specs


# ------------------------------------------------------------------ stack -> plates

def plate_of(name, wafers):
    """The plate of a wafer: its inventory row, else the _P<n>_ part of its name."""
    w = wafers[wafers["wafer"] == name]
    if len(w) and w.iloc[0]["plate"]:
        return str(w.iloc[0]["plate"])
    m = re.search(r"_(P\d+)(_|$)", name)
    return m.group(1) if m else None


def _devices(text):
    return {int(t) for t in str(text or "").replace(",", ";").split(";") if t.strip().isdigit()}


def lineage(stack, wafers, stacks):
    """The inventory's record of a full stack: {"top": stack row name, "wafers": {plate: wafer}, "good":
    {devices}, "defective": {devices}}, or None if it isn't there. The top row is the one named `stack`
    or `stack`_..., without a parent; with several (stacking not finished), the one with the most wafers."""
    names = stacks["stack"].astype(str)
    rows = stacks[((names == stack) | names.str.startswith(stack + "_")) & (stacks["parent"].astype(str) == "")]
    if not len(rows):
        return None
    tops = sorted(((inventory.wafers_of(r["stack"], stacks), r) for _, r in rows.iterrows()),
                  key=lambda t: len(t[0]), reverse=True)
    found, row = tops[0]
    plates = {}
    for w in found:
        p = plate_of(w, wafers)
        if p:
            plates.setdefault(p, w)
    return {"top": row["stack"], "wafers": plates, "good": _devices(row.get("good_devices")),
            "defective": _devices(row.get("defective_devices"))}


# ------------------------------------------------------------------ metrology

def _types(plates):
    """The measurement types with an analysis whose devices are the device map's (not P3 alignment marks)."""
    from . import analyses
    for ms in plates.values():
        for m in ms:
            if m.positions.name != wafer.DEFAULT_POSITIONS.name:
                continue
            try:
                analysis = analyses.name_of(m.load_config())
            except (OSError, ValueError):
                continue
            if analysis != "none":
                yield m, analysis


def _positions(path, cache):
    if path not in cache:
        try:
            cache[path] = wafer.load_positions(path)
        except Exception:   # no map: the devices by number
            cache[path] = None
    return cache[path]


def metrology(units, plates, links, progress=None):
    """(columns, {column: Parameter}): every parameter of every measurement type, one row per unit (index
    of `units`), for the device `unit` of the wafer the unit's stack uses on that plate."""
    params, columns = {}, {}
    positions, loaded = {}, {}
    types = list(_types(plates))
    for i, (m, analysis) in enumerate(types, 1):
        if progress:
            progress(f"reading the results of {m.key} ({i}/{len(types)})...")
        results = wafer.find_results(m.output)
        rows = []
        for _, u in units.iterrows():
            stack, link = u["stack"], links.get(u["stack"])
            name = stack if stack in results else (link or {}).get("wafers", {}).get(m.plate)
            row = None
            if name in results and pd.notna(u["unit"]):
                folder = results[name]
                if folder not in loaded:
                    try:
                        loaded[folder] = wafer.load_results(folder, _positions(m.positions, positions))[0]
                    except Exception:
                        loaded[folder] = None
                devices = loaded[folder]
                if devices is not None:
                    match = devices[devices["device"] == int(u["unit"])]
                    row = match.iloc[0] if len(match) else None
            rows.append(row if row is not None else pd.Series(dtype=object))
        df = pd.DataFrame([r.to_dict() for r in rows], index=units.index)
        if df.dropna(how="all").empty:
            continue
        try:
            metrics = wafer.load_tolerances(m.tolerances, analysis)
        except Exception:
            metrics = wafer.default_metrics(analysis)
        for p in wafer.parameters(df, metrics):
            if p.column is None:
                continue
            values = p.values(df)
            if not values.notna().any():
                continue
            col = f"{m.key}: {p.label}"
            columns[col] = values.to_numpy()
            params[col] = Parameter(col, m.key, m.plate, p.label, p.metric)
        status = df.apply(lambda r: wafer.SEVERITY[wafer.overall(r, metrics)], axis=1).replace(0, np.nan)
        if status.notna().any():
            col = f"{m.key}: overall status (1 pass, 2 warn, 3 fail)"
            columns[col] = status.to_numpy()
            params[col] = Parameter(col, m.key, m.plate, "overall status (1 pass, 2 warn, 3 fail)")
    return pd.DataFrame(columns, index=units.index), params


# ------------------------------------------------------------------ everything

FOCUS = "focus_contact_um"   # spectrometers.csv column that is both a parameter and a spec
FOCUS_PARAM = "Spectrometer: Focus-to-contact distance [um]"


def load(folder=None, id_pattern=None, plates=None, wafers=None, stacks=None, progress=None, mode=NEWEST,
         spectrometers=None):
    """The spectrometer units joined to the metrology of their plates (see the module docstring).
    Defaults: the current project's spectrometer folder and ID pattern, measurement types and inventory
    (wafers, stacks, spectrometers). `mode`: NEWEST or DELIVERED analysis of each unit (see pick)."""
    proj = project_mod.load(workspace.PROJECT) if folder is None or id_pattern is None else None
    folder = folder if folder is not None else proj.spectrometer.get("data")
    id_pattern = id_pattern or (proj.spectrometer["id_pattern"] if proj else project_mod.SPECTROMETER_ID)
    notes = []
    if folder is None:
        raise FileNotFoundError("No spectrometer folder: set `spectrometer: data:` in the project's project.yaml")
    if not Path(folder).is_dir():
        raise FileNotFoundError(f"Spectrometer folder not found: {folder}")
    if progress:
        progress(f"looking for spectrometer results in {Path(folder).name}...")
    if spectrometers is None:
        spectrometers = inventory.load_spectrometers()
    delivered = {inventory.spectrometer_id(r["stack"], r["unit"]): r["delivered_analysis"]
                 for r in spectrometers.to_dict("records") if r["delivered_analysis"] and str(r["unit"]).isdigit()}
    units, specs = load_spectrometers(folder, id_pattern, mode, delivered)
    if units.empty:
        return Data(units, specs, {}, [f"No spectrometer results (results.json) below {folder}"])
    if wafers is None or stacks is None:
        wafers, stacks = inventory.load()
    plates = plates if plates is not None else measurements.load()

    links = {}
    for stack in units["stack"].dropna().unique():
        links[stack] = lineage(stack, wafers, stacks)
    units["linked"] = units["stack"].map(lambda s: links.get(s) is not None)
    units["inventory"] = [
        "" if not links.get(s) or pd.isna(u) else
        "good" if int(u) in links[s]["good"] else "defective" if int(u) in links[s]["defective"] else ""
        for s, u in zip(units["stack"], units["unit"])]
    for plate in [p for p in plates if p != "Full Stack"]:
        units[f"wafer:{plate}"] = units["stack"].map(lambda s: (links.get(s) or {}).get("wafers", {}).get(plate, ""))

    bad = units.loc[units["stack"].isna(), "spectrometer_id"].tolist()
    if bad:
        notes.append(f"IDs not matching the ID pattern (no stack / unit): {', '.join(bad)}")
    missing = sorted(s for s, link in links.items() if link is None)
    if missing:
        notes.append(f"Not in inventory/stacks.csv, so no plate data (add them in the Inventory tab): "
                     f"{', '.join(missing)}")

    values, params = metrology(units, plates, links, progress)
    units = pd.concat([units, values], axis=1)

    # the focus-to-contact distance (inventory, Spectrometers tab): a parameter and a spec
    focus = {(r["stack"], int(r["unit"])): inventory.number(r[FOCUS])
             for r in spectrometers.to_dict("records") if str(r["unit"]).isdigit()}
    v = [focus.get((s, int(u))) if pd.notna(u) else None for s, u in zip(units["stack"], units["unit"])]
    v = pd.to_numeric(pd.Series(v, index=units.index, dtype=object), errors="coerce")
    if v.notna().any():
        units[FOCUS_PARAM] = v
        params[FOCUS_PARAM] = Parameter(FOCUS_PARAM, "Spectrometer", "Spectrometer", "Focus-to-contact distance [um]",
                                        spec=FOCUS)
        specs[FOCUS] = Spec(FOCUS, "Focus-to-contact distance", "um", None, None)
        units[SPEC + FOCUS] = v
        units[PASSED + FOCUS] = None
    empty = units.loc[units[list(params)].isna().all(axis=1) if params else units.index, "spectrometer_id"]
    if len(empty):
        notes.append(f"No metrology data at all: {', '.join(empty)}")
    return Data(units, specs, params, notes)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Spectrometer performance joined to the plate metrology.")
    ap.add_argument("--data", help="folder of spectrometer results (default: project.yaml spectrometer: data)")
    ap.add_argument("--csv", help="write the joined table (one row per unit) to this file")
    ap.add_argument("--spec", help="list the parameters most correlated with this check, e.g. fwhm_max_nm")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--min-n", type=int, default=4)
    ap.add_argument("--mode", choices=[m.lower() for m in MODES], default="newest",
                    help="which analysis of each unit: the newest, or the delivered one (else the newest)")
    a = ap.parse_args(argv)
    proj = project_mod.load(workspace.PROJECT)
    data = load(Path(a.data) if a.data else proj.spectrometer.get("data"), proj.spectrometer["id_pattern"],
                progress=print, mode=next(m for m in MODES if m.lower() == a.mode))
    t = data.table
    print(f"\n{len(t)} unit(s), {len(data.specs)} spec(s), {len(data.params)} metrology parameter(s)")
    cols = ["spectrometer_id", "stack", "unit", "linked", "inventory", FAILED, "analysis_used"] + \
        [c for c in t if c.startswith("wafer:")]
    print(t[[c for c in cols if c in t]].to_string(index=False))
    for n in data.notes:
        print("Note:", n)
    if a.csv:
        t.to_csv(a.csv, index=False)
        print("Wrote", a.csv)
    if a.spec:
        rho, n = data.correlations(min_n=a.min_n)
        col = SPEC + a.spec
        if col not in rho:
            raise SystemExit(f"No spec {a.spec!r}; one of {', '.join(data.specs)}")
        r = rho[col].dropna()
        k = n.loc[r.index, col]
        order = pd.DataFrame({"abs": r.abs().round(6), "n": k}).sort_values(["abs", "n"], ascending=False).index[:a.top]
        print(f"\nSpearman rho with {data.specs[a.spec].title}:")
        for c in order:
            print(f"  {r[c]:+.2f}  n={n.loc[c, col]:<3d} {c}")


if __name__ == "__main__":
    main()

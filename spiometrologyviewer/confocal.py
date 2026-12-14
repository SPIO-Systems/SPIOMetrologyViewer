"""Confocal height / thickness maps (measured with ZaberControl) and the full stack layer thicknesses
per device, for the Confocal tab and the plates' "Confocal & layers" tabs (gui_confocal.py).

Confocal files are ZaberControl's .xlsx files, in the folder project.yaml `confocal: data` names:

    <name> <YYYY-MM-DD> <HH_MM_SS> <height|thickness>.xlsx    e.g. 17013_2_T4_12 2026-12-01 11_03_36 thickness.xlsx
    <name>_<YYYYMMDD>_<HHMMSS>[_passN].xlsx                   (older ZaberControl versions)

with a sheet "Points": X (mm), Y (mm), Height (um) or Thickness (um), Std (um), Valid samples,
Intensity (%). The name tells the wafer (17013_2_P2_08: plate P2) or template (17013_2_T4_12: a
template of P4, `template_pattern`).

Coordinates: a confocal point (x, y) + `offset_mm` is a position on the device position map, and is
matched to the nearest device. Templates are measured with flipped polarity, so their X is mirrored
relative to the wafers (`template_mirror_x`): for the device match it is mirrored back about the
middle of the position map.

Layer thicknesses: the Full Stack "Layer thicknesses" results (results.csv per stack, one row per
device: <Layer>_px, and <Layer>_um once um_per_px is calibrated). A plate wafer's layers are those of
the full stack it was built into (inventory/stacks.csv), and the layers of plate Pn are those with n in
their name: P2 -> P1P2_Glue, P2_Polymer, P2_Glass, P2P3_Glue.

The surface fit, tilt and stats are copied from ZaberControl (zaber_control/heightmap.py), working on
arrays x, y, z instead of HeightPoints: z = polynomial in u = (x - x0)/scale, v = (y - y0)/scale.
Tilt: plane z = c + p·x + q·y (p, q in um/mm), A = atan(q) about X, B = atan(p) about Y.
"""
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import wafer

# ------------------------------------------------------------------ fit (from ZaberControl heightmap.py)

MAX_DEGREE = 8


def poly_exponents(degree):
    """(i, j) exponent pairs of x^i y^j with i + j <= degree, ordered by total degree."""
    return [(i, d - i) for d in range(degree + 1) for i in range(d, -1, -1)]


def n_terms(degree):
    return (degree + 1) * (degree + 2) // 2


@dataclass
class PolyFit:
    degree: int
    exps: list
    coeffs: np.ndarray   # in normalised coordinates u = (x - x0)/scale, v = (y - y0)/scale
    x0: float
    y0: float
    scale: float
    rms: float
    n_points: int = 0

    def evaluate(self, x, y):
        u = (np.asarray(x, dtype=float) - self.x0) / self.scale
        v = (np.asarray(y, dtype=float) - self.y0) / self.scale
        z = np.zeros(np.broadcast(u, v).shape)
        for c, (i, j) in zip(self.coeffs, self.exps):
            z = z + c * u ** i * v ** j
        return z


def _valid(x, y, z):
    x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    return x[ok], y[ok], z[ok]


def fit_poly(x, y, z, degree):
    """Least-squares fit of a total-degree polynomial. Non-finite points are ignored."""
    if not 1 <= degree <= MAX_DEGREE:
        raise ValueError(f"Degree must be 1-{MAX_DEGREE}")
    x, y, z = _valid(x, y, z)
    need = n_terms(degree)
    if len(z) < need:
        raise ValueError(f"Degree {degree} needs at least {need} valid points (have {len(z)})")
    x0, y0 = float(x.mean()), float(y.mean())
    scale = float(max(np.abs(x - x0).max(), np.abs(y - y0).max())) or 1.0
    u, v = (x - x0) / scale, (y - y0) / scale
    exps = poly_exponents(degree)
    a = np.column_stack([u ** i * v ** j for i, j in exps])
    coeffs, _, rank, _ = np.linalg.lstsq(a, z, rcond=None)
    if rank < need:
        raise ValueError(f"The points don't determine a degree {degree} surface "
                         f"(e.g. they lie on a line); use a lower degree")
    resid = z - a @ coeffs
    return PolyFit(degree, exps, coeffs, x0, y0, scale, float(np.sqrt(np.mean(resid ** 2))), len(z))


def plane_slopes(x, y, z):
    """(p, q): slopes of the best-fit plane along X and Y, in z units per mm."""
    f = fit_poly(x, y, z, 1)
    return float(f.coeffs[1] / f.scale), float(f.coeffs[2] / f.scale)


def tilt_angles(p_um_per_mm, q_um_per_mm):
    """(A, B) in degrees: A about X (from the slope along Y), B about Y (from the slope along X)."""
    return (math.degrees(math.atan(q_um_per_mm * 1e-3)), math.degrees(math.atan(p_um_per_mm * 1e-3)))


def stats(z):
    """(min, max, range) of the finite values; NaNs if there are none."""
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    if z.size == 0:
        return math.nan, math.nan, math.nan
    lo, hi = float(z.min()), float(z.max())
    return lo, hi, hi - lo


def convex_hull(xy):
    """Counter-clockwise convex hull (monotone chain) of an (N, 2) array."""
    pts = sorted(set(map(tuple, np.asarray(xy, dtype=float))))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def inside_hull(hull, x, y, tol=1e-9):
    """Boolean mask of points (x, y) inside or on a CCW convex hull."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(hull) < 3:
        return np.zeros(np.broadcast(x, y).shape, dtype=bool)
    span = float(np.ptp(hull, axis=0).max()) or 1.0
    mask = np.ones(np.broadcast(x, y).shape, dtype=bool)
    for k in range(len(hull)):
        ax, ay = hull[k]
        bx, by = hull[(k + 1) % len(hull)]
        mask &= (bx - ax) * (y - ay) - (by - ay) * (x - ax) >= -tol * span * span
    return mask


def surface_grid(x, y, z, fit, n=60, subtract=None):
    """The fit on an n x n grid over the points, NaN outside their convex hull."""
    x, y, _ = _valid(x, y, z)
    gx, gy = np.meshgrid(np.linspace(x.min(), x.max(), n), np.linspace(y.min(), y.max(), n))
    gz = fit.evaluate(gx, gy)
    if subtract is not None:
        gz = gz - subtract.evaluate(gx, gy)
    gz = np.where(inside_hull(convex_hull(np.column_stack([x, y])), gx, gy), gz, np.nan)
    return gx, gy, gz


@dataclass
class Analysis:
    """The numbers ZaberControl's Height map tab shows, for points x, y, z."""
    fit: PolyFit
    plane: PolyFit
    p: float          # plane slope along X, z units / mm
    q: float          # along Y
    a_deg: float      # tilt about X
    b_deg: float      # tilt about Y
    zmin: float
    zmax: float
    range: float      # of the points, after subtracting the plane if asked (flatness; TTV for thickness)
    n: int


def analyse(x, y, z, degree=2, subtract_plane=False):
    fit = fit_poly(x, y, z, min(degree, max_degree(len(_valid(x, y, z)[2]))))
    plane = fit_poly(x, y, z, 1)
    p, q = float(plane.coeffs[1] / plane.scale), float(plane.coeffs[2] / plane.scale)
    a, b = tilt_angles(p, q)
    xv, yv, zv = _valid(x, y, z)
    lo, hi, rng = stats(zv - plane.evaluate(xv, yv) if subtract_plane else zv)
    return Analysis(fit, plane, p, q, a, b, lo, hi, rng, len(zv))


def max_degree(n_points):
    """The highest degree `n_points` points can determine (at least 1)."""
    d = 1
    while d < MAX_DEGREE and n_terms(d + 1) <= n_points:
        d += 1
    return d


# ------------------------------------------------------------------ files

NAME_RE = re.compile(r"^(?P<name>.+?) (?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}_\d{2}_\d{2})"
                     r"(?: (?P<quantity>height|thickness))?$", re.IGNORECASE)
OLD_NAME_RE = re.compile(r"^(?P<name>.+?)_(?P<date>\d{8})_(?P<time>\d{6})(?:_pass\d+)?$")
PLATE_RE = re.compile(r"(?:^|_)P(\d+)(?:_|$)")
TEMPLATE_PATTERN = r"_T(\d+)_"
MIRROR_NOTE = ("TEMPLATE: measured with flipped polarity, so X is mirrored relative to the wafers")


@dataclass
class ConfocalFile:
    path: Path
    name: str              # wafer or template, e.g. 17013_2_P2_08
    time: datetime = None
    quantity: str = "height"   # height or thickness
    template: bool = False
    plate: str = None      # P2; for a template the plate it is a template of (T4 -> P4)

    @property
    def label(self):
        t = f"{self.time:%Y-%m-%d %H:%M}" if self.time else "?"
        return f"{self.name}   {t}   {self.quantity}" + ("   [template, X mirrored]" if self.template else "")


def parse_name(path, template_pattern=TEMPLATE_PATTERN):
    """The ConfocalFile of `path`, from its name (any name works; unknown parts stay None)."""
    path = Path(path)
    stem, t, quantity = path.stem, None, None
    m = NAME_RE.match(stem)
    if m:
        stem, quantity = m["name"], m["quantity"]
        t = datetime.strptime(f"{m['date']} {m['time']}", "%Y-%m-%d %H_%M_%S")
    elif m := OLD_NAME_RE.match(stem):
        stem = m["name"]
        t = datetime.strptime(m["date"] + m["time"], "%Y%m%d%H%M%S")
    quantity = (quantity or ("thickness" if "thickness" in path.stem.lower() else "height")).lower()
    tm = re.search(template_pattern, f"_{stem}_") if template_pattern else None
    if tm:
        return ConfocalFile(path, stem, t, quantity, True, f"P{int(tm.group(1))}" if tm.groups() else None)
    pm = PLATE_RE.search(stem)
    return ConfocalFile(path, stem, t, quantity, False, f"P{int(pm.group(1))}" if pm else None)


def find_files(folder, template_pattern=TEMPLATE_PATTERN):
    """The confocal files in `folder` (and below), newest first."""
    if not folder or not Path(folder).is_dir():
        return []
    files = [parse_name(p, template_pattern) for p in Path(folder).rglob("*.xlsx") if not p.name.startswith("~$")]
    return sorted(files, key=lambda f: (f.time or datetime.min, f.name), reverse=True)


def _column(headers, *starts, exclude=()):
    """Index of the first header starting with one of `starts` (lower case), or None."""
    for s in starts:
        for i, h in enumerate(headers):
            if h.startswith(s) and not any(h.startswith(e) for e in exclude):
                return i
    return None


def load_points(path, quantity=None):
    """The points of a confocal file: DataFrame x, y, value, std, n_valid, intensity (value and std in
    um; NaN where there was no valid reading). `quantity` (height / thickness) picks the column if the
    file has both; default the one in the file name."""
    from openpyxl import load_workbook

    quantity = quantity or parse_name(path).quantity
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb["Points"] if "Points" in wb.sheetnames else wb.worksheets[0]
        rows = [r for r in ws.iter_rows(values_only=True) if r and any(v is not None for v in r)]
    finally:
        wb.close()
    if not rows:
        raise ValueError(f"{Path(path).name}: no points")
    headers = [str(h or "").strip().lower() for h in rows[0]]
    ix, iy = _column(headers, "x"), _column(headers, "y")
    ih, it = _column(headers, "height"), _column(headers, "thickness", exclude=("thickness std",))
    if ix is None or iy is None or (ih is None and it is None):
        raise ValueError(f"{Path(path).name}: no X, Y and Height / Thickness columns in {rows[0]}")
    if quantity == "thickness" and it is not None or ih is None:
        iv, istd = it, _column(headers, "thickness std")
        if istd is None and ih is None:   # thickness-only file: the plain Std column
            istd = _column(headers, "std")
        ivalid = _column(headers, "valid thickness") if ih is not None else _column(headers, "valid")
    else:
        iv, istd, ivalid = ih, _column(headers, "std"), _column(headers, "valid samples", "valid")
    iint = _column(headers, "intensity")

    def num(r, i):
        if i is None or i >= len(r):
            return np.nan
        try:
            return float(r[i])
        except (TypeError, ValueError):
            return np.nan

    df = pd.DataFrame([{"x": num(r, ix), "y": num(r, iy), "value": num(r, iv), "std": num(r, istd),
                        "n_valid": num(r, ivalid), "intensity": num(r, iint)} for r in rows[1:]])
    return df.dropna(subset=["x", "y"]).reset_index(drop=True)


# ------------------------------------------------------------------ devices

def mirror_center(positions):
    """X about which a template's X is mirrored: the middle of the position map."""
    xs = [x for x, _ in positions.values()]
    return (min(xs) + max(xs)) / 2 if xs else 0.0


def to_device_frame(x, y, offset=(0.0, 0.0), mirror_x=False, positions=None):
    """Confocal coordinates -> position map coordinates (mirrored back in X for a template)."""
    xd = np.asarray(x, dtype=float) + offset[0]
    yd = np.asarray(y, dtype=float) + offset[1]
    if mirror_x:
        xd = 2 * mirror_center(positions or {}) - xd
    return xd, yd


def assign_devices(df, positions, offset=(0.0, 0.0), mirror_x=False):
    """`df` (x, y) with xd, yd (on the position map) and the nearest `device` (NaN if farther than
    half the device pitch, or without a position map)."""
    df = df.copy()
    df["xd"], df["yd"] = to_device_frame(df["x"], df["y"], offset, mirror_x, positions)
    df["device"] = np.nan
    if not positions or df.empty:
        return df
    devs = np.array(list(positions.keys()))
    pos = np.array(list(positions.values()), dtype=float)
    pitch = min(wafer_pitch(pos[:, 0]), wafer_pitch(pos[:, 1]))
    d = np.hypot(df["xd"].to_numpy()[:, None] - pos[None, :, 0], df["yd"].to_numpy()[:, None] - pos[None, :, 1])
    k = d.argmin(axis=1)
    df["device"] = np.where(d[np.arange(len(df)), k] <= pitch / 2, devs[k], np.nan)
    return df


def wafer_pitch(values):
    d = np.diff(np.unique(np.round(values, 6)))
    return float(d[d > 0].min()) if (d > 0).any() else 1.0


def device_values(df, column="value"):
    """{device: mean `column`} of the points with a device."""
    d = df.dropna(subset=["device", column])
    return {int(k): float(v) for k, v in d.groupby("device")[column].mean().items()}


# ------------------------------------------------------------------ layer thicknesses

TOTAL = "Total stack"


def plate_numbers(layer):
    """Plate numbers in a layer name: P1P2_Glue -> {1, 2}, P3_Polymer+P3P4_Glue -> {3, 4}."""
    return {int(n) for n in re.findall(r"P(\d+)", layer)}


def layers_of_plate(plate, layers):
    """The layers of plate Pn: its glass and polymer and the glues on both sides (n in their name)."""
    m = re.search(r"\d+", str(plate))
    return [lay for lay in layers if m and int(m.group()) in plate_numbers(lay)] if m else []


def layer_table(out_dir):
    """(DataFrame indexed by device, one column per layer in results.csv order plus TOTAL, unit): the
    thicknesses of a stack's results.csv, in um if calibrated (um_per_px set), else in px."""
    res = pd.read_csv(Path(out_dir) / "results.csv")
    res["device"] = res["image"].map(wafer.device_number)
    res = res.dropna(subset=["device"]).drop_duplicates("device", keep="last")
    res["device"] = res["device"].astype(int)
    layers = [c[:-3] for c in res.columns if c.endswith("_px") and c not in ("stack_px", "um_per_px")]
    um = [f"{n}_um" for n in layers]
    use_um = bool(layers) and all(c in res for c in um) and res[um].notna().any().any()
    suffix, unit = ("_um", "um") if use_um else ("_px", "px")
    table = pd.DataFrame({n: pd.to_numeric(res[n + suffix], errors="coerce").to_numpy() for n in layers},
                         index=res["device"].to_numpy())
    total = "stack_um" if use_um and "stack_um" in res else "stack_px"
    if total in res:
        table[TOTAL] = pd.to_numeric(res[total], errors="coerce").to_numpy()
    table.index.name = "device"
    return table.sort_index(), unit


def same_wafer(a, b):
    """Wafer names that are the same up to the project prefix: P1_00 and 17013_2_P1_00."""
    a, b = str(a), str(b)
    return bool(a) and bool(b) and (a == b or a.endswith("_" + b) or b.endswith("_" + a))


def full_stack_of(top):
    """17013_2_FS01_P12345 -> 17013_2_FS01 (unchanged if it has no _FSn)."""
    m = re.match(r"^(.+?_FS\d+)", str(top))
    return m.group(1) if m else str(top)


def stack_of_wafer(name, stacks):
    """(full stack, first stack) that wafer `name` is in, from inventory stacks.csv (DataFrame with
    stack, item_a, item_b, parent), or (None, None)."""
    if stacks is None or not len(stacks):
        return None, None
    rows = stacks[stacks["item_a"].map(lambda v: same_wafer(v, name)) |
                  stacks["item_b"].map(lambda v: same_wafer(v, name))]
    if not len(rows):
        return None, None
    first = top = str(rows.iloc[0]["stack"])
    seen = {top}
    while True:
        r = stacks[stacks["stack"] == top]
        parent = str(r.iloc[0]["parent"]) if len(r) and pd.notna(r.iloc[0]["parent"]) else ""
        if not parent or parent in seen:
            break
        top = parent
        seen.add(top)
    return full_stack_of(top), first


def plate_wafers(plate, files=(), wafers=None, stacks=None):
    """Wafer names of `plate`, from the confocal files and the inventory (wafers.csv, stacks.csv),
    without templates; names that are the same wafer (P1_00, 17013_2_P1_00) are listed once."""
    names = [f.name for f in files if not f.template and f.plate == plate]
    if wafers is not None and len(wafers):
        names += [str(w) for w in wafers.loc[wafers["plate"] == plate, "wafer"]]
    if stacks is not None and len(stacks):
        for col in ("item_a", "item_b"):
            for v in stacks[col]:
                m = PLATE_RE.search(str(v))
                if m and f"P{int(m.group(1))}" == plate and "_FS" not in str(v):
                    names.append(str(v))
    out = []
    for n in sorted(set(names), key=len, reverse=True):   # the longest (with the project prefix) first
        if not any(same_wafer(n, o) for o in out):
            out.append(n)
    return sorted(out)

"""Comparison of a plate's 3D scan with the scan of its master (P2 with Master2, P4 with Master4).

The plates are replicated from a master, so each plate device is compared with the master device of
the same number (17013_2_P4_007_G001 with 17013_2_M4_007_G001). A measurement type gets a master by
`master: <plate/type>` in measurements.yaml (e.g. P4 3D profile: `master: M4/3D profile`);
measurements.Measurement.load_config passes where its scans are in the config's private `_master`
section (never saved, see io.save_config). Without it the step does nothing.

  1. The master scan is analysed with the same parameters as the plate (so both numbers come from
     the same fit), and cached in `_master.cache` (the type's output folder / master_cache): the
     binned, leveled height map and its results row.
  2. Its numbers are compared with the plate's: the module's MASTER_DELTAS, e.g. d_roc_pct =
     100 (R_plate - R_master) / R_master.
  3. Map difference: the master's height map is moved onto the plate's (shift, rotation about the
     rim centre), scaled in height (plate = k master: k < 1 is height shrinkage) and given a piston
     (and, optionally, a tilt), by least squares over the plate's analysed area. What is left is
     the plate's shape error with respect to its master: rms, PV and Zernike terms.

All lengths are um, the difference in nm.
"""
import copy
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import yaml
from matplotlib.figure import Figure
from scipy import ndimage, optimize

from . import io
from .wafer import Metric, device_number

CACHE_VERSION = 1
ROT_ARM_UM = 1000.0   # rotation is fitted as the shift it gives 1 mm from the centre (same scale as dx, dy)

SUMMARY_COLUMNS = ["master_image", "to_master_rms_nm", "to_master_pv_nm", "to_master_rect_rms_nm",
                   "height_vs_master_pct", "master_dx_um", "master_dy_um", "master_rot_deg",
                   "to_master_focus_nm", "to_master_astig_nm", "to_master_coma_nm", "to_master_midfreq_rms_nm"]

# Informative until set from a few wafers (enabled: false keeps them out of the overall colour)
METRICS = [
    Metric("to_master_rms_nm", "Residual to master rms [nm]", 200, 400, 10, enabled=False),
    Metric("to_master_midfreq_rms_nm", "Residual to master w/o Zernike rms [nm]", 100, 200, 5, enabled=False),
    Metric("height_vs_master_pct", "|Height scale vs master - 100| [%]", 3, 6, 0.1, abs=True, enabled=False),
]

_scan_cache = {}      # (folder, glob) -> (mtime, [paths])
_ref_cache = {}       # cache file -> reference, the last few


DEFAULTS = {"fit_rotation": True, "fit_scale": True, "fit_tilt": False, "flip": "none"}


def options(cfg):
    """The config's fit options (with defaults, for configs written before the master comparison)."""
    return {**DEFAULTS, **(cfg.get("master") or {})}


# ---------------------------------------------------------------- finding and analysing the master scan

def _folders(info):
    base, images = Path(info["base"]), str(info["images"])
    if "*" not in images:
        return [base / images]
    return [p for p in sorted(base.glob(images, case_sensitive=False)) if p.is_dir()]


def _images(folder, pattern):
    try:
        mtime = folder.stat().st_mtime
    except OSError:
        return []
    key = (str(folder), pattern)
    if _scan_cache.get(key, (None,))[0] != mtime:
        _scan_cache[key] = (mtime, io.list_images(folder, pattern))
    return _scan_cache[key][1]


def find_scan(cfg, name):
    """The master scan of the device in image `name` (same device number), or None."""
    info = cfg.get("_master")
    dev = device_number(name)
    if not info or dev is None:
        return None
    for folder in _folders(info):
        for p in _images(folder, info.get("glob")):
            if device_number(p.name) == dev:
                return p
    return None


def master_config(cfg):
    """The plate's config as the master scan is analysed with: without the comparison's keys, with the
    master's own design values (project.DESIGN "<analysis>@master", e.g. its nominal R)."""
    c = copy.deepcopy({k: v for k, v in cfg.items() if k != "_master"})
    for path, value in (cfg.get("_master") or {}).get("design", []):
        d = c
        for k in path[:-1]:
            d = d.setdefault(k, {})
        d[path[-1]] = copy.deepcopy(value)
    return c


def _config_key(cfg):
    """The parameters that change the master's analysis (not the output, not the comparison's own)."""
    c = {k: v for k, v in master_config(cfg).items() if k not in ("master", "output")}
    return yaml.safe_dump(c, sort_keys=True)


def _cache_file(cfg, path, module):
    st = path.stat()
    h = hashlib.sha1(f"{CACHE_VERSION}|{module}|{path}|{st.st_mtime}|{st.st_size}|{_config_key(cfg)}".encode())
    return Path(cfg["_master"]["cache"]) / f"{path.stem}_{h.hexdigest()[:12]}.npz"


def _jsonable(m):
    out = {}
    for k, v in m.items():
        if isinstance(v, (bool, np.bool_)):
            out[k] = bool(v)
        elif isinstance(v, (int, float, np.integer, np.floating)):
            out[k] = float(v)
        else:
            out[k] = str(v)
    return out


def analyse(path, cfg, steps, metrics_fn):
    """The master scan analysed like the plate (the steps before "master"), cached on disk:
    {name, z (leveled, NaN where unreliable), valid (inside the rim), sx, sy, centre (rim centre),
    aperture, metrics (results row)}."""
    module = steps[0][1].__module__
    f = _cache_file(cfg, path, module)
    if f in _ref_cache:
        return _ref_cache[f]
    ref = None
    if f.exists():
        try:
            d = np.load(f, allow_pickle=False)
            ref = {"name": str(d["name"]), "z": d["z"], "valid": d["valid"], "sx": float(d["sx"]),
                   "sy": float(d["sy"]), "centre": tuple(d["centre"]), "aperture": float(d["aperture"]),
                   "metrics": json.loads(str(d["metrics"]))}
        except (OSError, ValueError, KeyError):
            ref = None
    if ref is None:
        mcfg = master_config(cfg)
        s = {"name": path.stem, "path": path}
        for key, fn in steps:
            if key in ("master", "metrics"):
                break
            s = {**s, **fn(s, mcfg)}
        z = np.where(s["reliable"], s["z"], np.nan).astype(np.float32)
        valid = np.isfinite(z)
        if np.isfinite(s["rim_radius"]):
            x = (np.arange(z.shape[1]) + 0.5) * s["sx"]
            y = (np.arange(z.shape[0]) + 0.5) * s["sy"]
            valid &= np.hypot(x[None, :] - s["rim_centre"][0], y[:, None] - s["rim_centre"][1]) < s["rim_radius"]
        ref = {"name": path.stem, "z": z, "valid": valid, "sx": s["sx"], "sy": s["sy"],
               "centre": tuple(s["rim_centre"]), "aperture": float(s["aperture"]),
               "metrics": _jsonable(metrics_fn(s, mcfg))}
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez_compressed(tmp, name=ref["name"], z=ref["z"], valid=ref["valid"], sx=ref["sx"], sy=ref["sy"],
                                centre=np.array(ref["centre"]), aperture=ref["aperture"],
                                metrics=json.dumps(ref["metrics"]))
            tmp.replace(f)
        except OSError:
            pass   # read-only output: analysed again next time
    _ref_cache[f] = ref
    while len(_ref_cache) > 4:
        _ref_cache.pop(next(iter(_ref_cache)))
    return ref


# ---------------------------------------------------------------- map difference

class Aligner:
    """Master height map moved onto plate points (x, y) around the plate centre `cp`."""

    def __init__(self, ref, cp, opts):
        self.ref, self.cp, self.opts = ref, cp, opts
        self.zm = np.nan_to_num(ref["z"], nan=0.0).astype(np.float64)
        self.okm = ref["valid"].astype(np.float64)
        self.fx = -1.0 if opts["flip"] == "x" else 1.0
        self.fy = -1.0 if opts["flip"] == "y" else 1.0

    def n_geom(self):
        return 3 if self.opts["fit_rotation"] else 2

    def sample(self, p, x, y):
        rot = p[2] / ROT_ARM_UM if self.opts["fit_rotation"] else 0.0
        u, v = (x - self.cp[0]) * self.fx, (y - self.cp[1]) * self.fy
        c, s = np.cos(rot), np.sin(rot)
        xm = self.ref["centre"][0] + p[0] + c * u - s * v
        ym = self.ref["centre"][1] + p[1] + s * u + c * v
        coords = np.array([ym / self.ref["sy"] - 0.5, xm / self.ref["sx"] - 0.5])
        zs = ndimage.map_coordinates(self.zm, coords, order=1, mode="constant", cval=0.0)
        ok = ndimage.map_coordinates(self.okm, coords, order=1, mode="constant", cval=0.0) > 0.999
        return zs, ok

    def columns(self, zs, x, y):
        cols = [np.ones_like(x)]
        if self.opts["fit_scale"]:
            cols.insert(0, zs)
        if self.opts["fit_tilt"]:
            cols += [(x - self.cp[0]) / 1000, (y - self.cp[1]) / 1000]
        return np.stack(cols, axis=1)

    def solve(self, p, x, y, z, keep=None):
        """Residual (um, NaN off the master) and the linear terms (scale, piston, tilt) for geometry p."""
        zs, ok = self.sample(p, x, y)
        use = ok if keep is None else ok & keep
        A = self.columns(zs, x, y)
        b = z - (0.0 if self.opts["fit_scale"] else zs)
        if use.sum() < A.shape[1] * 10:
            return np.full(x.shape, np.nan), None
        coef = np.linalg.lstsq(A[use], b[use], rcond=None)[0]
        res = np.where(ok, b - A @ coef, np.nan)
        return res, coef


def align(s, ref, area, opts, n_max=40_000):
    """Best match of the master onto the plate over `area`. -> (geometry p, linear coef, aligner)."""
    from .lens3d import subsample
    rr, cc = subsample(area, n_max)
    x, y = (cc + 0.5) * s["sx"], (rr + 0.5) * s["sy"]
    z = s["z"][rr, cc].astype(np.float64)
    al = Aligner(ref, s["rim_centre"], opts)
    keep = np.ones(x.shape, bool)

    def fun(p):
        res, _ = al.solve(p, x, y, z, keep)
        return np.where(keep & np.isfinite(res), res, np.where(keep, 1.0, 0.0))   # off the master: 1 um

    p = np.zeros(al.n_geom())
    for _ in range(2):   # the second pass without outliers (dirt, defects)
        p = optimize.least_squares(fun, p, loss="soft_l1", f_scale=0.05, diff_step=1e-3).x
        res, _ = al.solve(p, x, y, z, keep)
        ok = np.isfinite(res)
        if ok.sum() < 100:
            break
        med = np.median(res[ok])
        mad = np.median(np.abs(res[ok] - med)) * 1.4826 + 1e-4
        keep = ok & (np.abs(res - med) <= 5 * mad)
    _, coef = al.solve(p, x, y, z, keep)
    return p, coef, al


def compare(s, cfg, ref):
    """Plate minus aligned master: {diff (nm map), geometry, scale, Zernike terms, rms ...}."""
    from .lens3d import grid, pv, rms, zernike_mag, zernike_split
    opts = options(cfg)
    area = s.get("compare_area")
    if area is None:
        area = s["fit_area"]
    if area.sum() < 500 or not np.isfinite(s["rim_radius"]):
        return None
    p, coef, al = align(s, ref, area, opts)
    if coef is None:
        return None
    x, y = grid(s)
    rr, cc = np.nonzero(area)
    xs, ys = x[cc], y[rr]
    zs, ok = al.sample(p, xs, ys)   # with the linear terms of the fit without outliers
    pred = al.columns(zs, xs, ys) @ coef + (0.0 if opts["fit_scale"] else zs)
    diff = np.full(area.shape, np.nan, np.float32)
    diff[rr[ok], cc[ok]] = (s["z"][rr[ok], cc[ok]] - pred[ok]) * 1000
    disk = s["fit_area"] & np.isfinite(diff)
    diff -= np.float32(np.nanmean(diff[disk])) if disk.any() else 0
    cx, cy = s["rim_centre"]
    zc, mid = zernike_split(s, diff, disk, cx, cy, s["aperture"], cfg["zernike"]["n_max"])
    rect = s.get("rect_area")
    # p moves plate coordinates onto the master: the plate is moved by -p against its master
    return {
        "diff": diff, "dx": -float(p[0]), "dy": -float(p[1]),
        "rot_deg": -float(np.degrees(p[2] / ROT_ARM_UM)) if opts["fit_rotation"] else 0.0,
        "scale": float(coef[0]) if opts["fit_scale"] else 1.0,
        "tilt": tuple(float(t) for t in coef[-2:]) if opts["fit_tilt"] else (0.0, 0.0),
        "rms_nm": rms(np.where(disk, diff, np.nan)), "pv_nm": pv(np.where(disk, diff, np.nan)),
        "rect_rms_nm": rms(np.where(rect, diff, np.nan)) if rect is not None else np.nan,
        "zernike": zc, "focus_nm": zc.get(4, np.nan) if zc else np.nan,
        "astig_nm": zernike_mag(zc, 5, 6), "coma_nm": zernike_mag(zc, 7, 8),
        "midfreq_rms_nm": rms(mid),
    }


# ---------------------------------------------------------------- pipeline step and results

def step(s, cfg, steps, metrics_fn):
    """Pipeline step "master" of a 3D analysis (`steps`: its STEPS, `metrics_fn`: its image_metrics)."""
    if not cfg.get("_master"):
        return {"master_ref": None, "master_cmp": None, "master_note": "No master for this measurement type "
                "(measurements.yaml: master: <plate/type>)."}
    path = find_scan(cfg, s["name"])
    if path is None:
        return {"master_ref": None, "master_cmp": None,
                "master_note": f"No master scan of device {device_number(s['name'])} in {cfg['_master']['images']}."}
    ref = analyse(path, cfg, steps, metrics_fn)
    cmp = compare(s, cfg, ref) if s["lens_found"] else None
    note = f"Master {ref['name']}" + ("" if cmp else ": no comparison (lens not found)")
    return {"master_ref": ref, "master_cmp": cmp, "master_note": note}


def metrics(s, cfg, m, deltas):
    """The results.csv columns of the comparison ({} without a master for the type)."""
    if not cfg.get("_master"):
        return {}
    ref, cmp = s.get("master_ref"), s.get("master_cmp")
    rm = ref["metrics"] if ref else {}
    out = {"master_image": ref["name"] if ref else ""}
    for col, src, kind in deltas:
        pv_, mv = m.get(src, np.nan), rm.get(src, np.nan)
        try:
            pv_, mv = float(pv_), float(mv)
        except (TypeError, ValueError):
            pv_ = mv = np.nan
        out[col] = mv if kind == "value" else pv_ - mv if kind == "diff" else (
            100.0 * (pv_ - mv) / mv if mv else np.nan)
    c = cmp or {}
    out.update({
        "to_master_rms_nm": c.get("rms_nm", np.nan), "to_master_pv_nm": c.get("pv_nm", np.nan),
        "to_master_rect_rms_nm": c.get("rect_rms_nm", np.nan),
        "height_vs_master_pct": 100.0 * c["scale"] - 100.0 if c else np.nan,
        "master_dx_um": c.get("dx", np.nan), "master_dy_um": c.get("dy", np.nan),
        "master_rot_deg": c.get("rot_deg", np.nan),
        "to_master_focus_nm": c.get("focus_nm", np.nan), "to_master_astig_nm": c.get("astig_nm", np.nan),
        "to_master_coma_nm": c.get("coma_nm", np.nan), "to_master_midfreq_rms_nm": c.get("midfreq_rms_nm", np.nan),
    })
    if "rect_area" not in s:
        out.pop("to_master_rect_rms_nm")
    return out


def annotation_lines(m, pct_col, label):
    """Lines for the result image: the main parameter change and the residual to the master."""
    if not m.get("master_image"):
        return []
    return [f"vs master {m['master_image']}: {label} {m.get(pct_col, np.nan):+.2f}%, height "
            f"{m['height_vs_master_pct']:+.2f}%, residual {m['to_master_rms_nm']:.0f} nm rms"]


# ---------------------------------------------------------------- plots and tuning GUI

def diff_range(diff):
    ok = np.isfinite(diff)
    return max(float(np.percentile(np.abs(diff[ok]), 99)) if ok.any() else 1.0, 1.0)


def panel_diff(fig, a, s):
    cmp = s.get("master_cmp")
    if not cmp:
        a.set_title("No master comparison")
        return
    d = cmp["diff"]
    v = diff_range(d)
    ny, nx = d.shape
    im = a.imshow(d, cmap="RdBu_r", vmin=-v, vmax=v, extent=[0, nx * s["sx"], ny * s["sy"], 0])
    fig.colorbar(im, ax=a, label="nm")
    a.set_title(f"Plate - master {s['master_ref']['name']}: {cmp['rms_nm']:.0f} nm rms\n"
                f"height scale {100 * cmp['scale']:.2f}%, shift {cmp['dx']:+.1f}, {cmp['dy']:+.1f} um, "
                f"rotation {cmp['rot_deg']:+.3f} deg", fontsize=9)
    a.set_xlabel("um")
    ok = np.isfinite(d)
    if ok.any():
        rr, cc = np.nonzero(ok)
        a.set_xlim(cc.min() * s["sx"], (cc.max() + 1) * s["sx"])
        a.set_ylim((rr.max() + 1) * s["sy"], rr.min() * s["sy"])


def panel_profile(a, s):
    """The difference to the master along x and y through the rim centre."""
    cmp = s.get("master_cmp")
    if not cmp:
        a.set_axis_off()
        return
    d = cmp["diff"]
    cx, cy = s["rim_centre"]
    iy = int(np.clip(cy / s["sy"] - 0.5, 0, d.shape[0] - 1))
    ix = int(np.clip(cx / s["sx"] - 0.5, 0, d.shape[1] - 1))
    band = 2
    with warnings.catch_warnings():   # columns outside the analysed area are all NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        rows = np.nanmean(d[max(0, iy - band):iy + band + 1, :], axis=0)
        cols = np.nanmean(d[:, max(0, ix - band):ix + band + 1], axis=1)
    a.plot((np.arange(d.shape[1]) + 0.5) * s["sx"] - cx, rows, label="along x")
    a.plot((np.arange(d.shape[0]) + 0.5) * s["sy"] - cy, cols, label="along y")
    a.axhline(0, color="k", lw=0.8)
    a.set_xlabel("distance from the lens centre [um]")
    a.set_ylabel("plate - master [nm]")
    a.set_title("Difference to the master through the centre")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)


def v_diff(s, cfg):
    from .lens3d import gray01, residual_rgb
    base = (gray01(s["z"]) * 0.6).astype(np.uint8)
    cmp = s.get("master_cmp")
    if not cmp:
        return base
    return residual_rgb(cmp["diff"], base, diff_range(cmp["diff"]))


def v_master(s, cfg):
    from .lens3d import gray01, height_rgb
    ref = s.get("master_ref")
    return height_rgb(np.where(ref["valid"], ref["z"], np.nan)) if ref else (gray01(s["z"]) * 0.3).astype(np.uint8)


def v_plots(s, cfg):
    from .lens3d import figure_rgb
    fig = Figure(figsize=(12, 5), dpi=90)
    ax = fig.subplots(1, 2)
    panel_diff(fig, ax[0], s)
    panel_profile(ax[1], s)
    fig.tight_layout()
    return figure_rgb(fig)


def i_master(s, cfg, deltas_fn=None):
    lines = [s.get("master_note", "")]
    ref, cmp = s.get("master_ref"), s.get("master_cmp")
    if ref and deltas_fn is not None:
        lines += deltas_fn(s, cfg, ref["metrics"])
    if cmp:
        lines.append(f"Map difference (plate - master, aligned): {cmp['rms_nm']:.0f} nm rms, PV {cmp['pv_nm']:.0f} nm"
                     + (f"; in the mirror rectangle {cmp['rect_rms_nm']:.0f} nm rms"
                        if np.isfinite(cmp["rect_rms_nm"]) else ""))
        lines.append(f"Height scale {100 * cmp['scale']:.3f}% of the master; the plate is shifted {cmp['dx']:+.1f}, "
                     f"{cmp['dy']:+.1f} um against the master (rim centres on each other) and turned {cmp['rot_deg']:+.3f} deg")
        lines.append(f"Zernike terms of the difference: focus {cmp['focus_nm']:+.0f} nm, astig {cmp['astig_nm']:.0f}, "
                     f"coma {cmp['coma_nm']:.0f}; without them {cmp['midfreq_rms_nm']:.0f} nm rms")
    return "\n".join(l for l in lines if l)


def step_ui(what, numbers, deltas_fn=None):
    """The tuning-GUI step "master" (`what`: lens / mirror, `numbers`: the parameters compared)."""
    from .gui_steps import P, StepUI
    return StepUI(
        "master", "Compare with the master",
        f"The master scan of the same device (measurements.yaml: master) is analysed with these same "
        f"parameters (cached in the output folder), and the {what}'s {numbers} compared with it. Then the "
        "master's height map is moved onto the plate's (shift and rotation around the rim centre), scaled "
        "in height (plate = scale x master; below 100% the plate is flatter) and offset, by least squares "
        "over the analysed area: what is left is the plate's error with respect to its master "
        "(red: plate higher). The first run on a device analyses its master too, which takes a while.",
        [P(("master", "fit_rotation"), "Fit rotation (0/1)", 0, 1, 1),
         P(("master", "fit_scale"), "Fit height scale (0/1)", 0, 1, 1,
          "Off: the master is only shifted and offset; a different height shows up as focus."),
         P(("master", "fit_tilt"), "Fit tilt (0/1)", 0, 1, 1,
          "Both maps are leveled on their own corners; a tilt of the lens against them is a replication "
          "error, so it is not removed by default. A tilt is nearly the same as a shift of a curved surface.")],
        {"Plate - master": v_diff, "Plots": v_plots, "Master scan": v_master},
        lambda s, c: i_master(s, c, deltas_fn))

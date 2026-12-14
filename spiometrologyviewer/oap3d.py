"""P2 3D profile: shape of the off-axis parabolic (OAP) mirrors from LEXT 3D microscope scans (.lext).

Each scan is one imprinted dome (the mirror is coated on it) in a recess, the flat surface around it
in the corners. Loading, leveling, finding the dome's rim, stitching and defects are those of the P4
lenses (lens3d.py); what differs is the shape:

  oap        the design OAP (oap_sag, parameters Xof, Pf, theta from project.yaml) is fitted to the dome:
             first with the design parameters and only its position, height and in-plane rotation
             free (the "design fit"), then also the focal length Pf and off-axis angle theta (the
             "free fit"; Xof too with oap.free_xof)
  shape      residual to the free fit (as the P4 residual is to the best sphere) and to the design
             fit, on the analysed disk and in the mirror rectangle (project.yaml mirror size, centred
             on the dome); Zernike terms of the residual over the disk
  master     comparison with the master scan of the same device (master.py)

The measured dome is z = z0 - sag(u, v) with (u, v) the scan's (x, y) around the vertex (x0, y0), turned
by phi: u runs along the off-axis direction. All lengths are um, residual heights nm. x right, y down.
"""
import cv2
import numpy as np
from matplotlib.figure import Figure
from scipy import optimize
from skimage.filters import threshold_otsu

from . import gui_steps, lens3d, master
from .gui_steps import StepUI, P
from .lens3d import (circle, figure_rgb, grid, points, pv, radius_map, residual_range, residual_rgb, rms,
                     gray01, height_rgb)
from .wafer import Metric


# ---------------------------------------------------------------- the surface

def oap_sag(x, y, xof, pf, theta):
    """Sag (um, >= 0 away from the vertex) of the off-axis parabola at (x, y) um from its vertex, x along
    the off-axis direction: focal length pf, off-axis distance xof, angle theta (rad)."""
    s = np.sin(theta)
    a = 4 * pf ** 2 - y ** 2 + (4 * pf ** 2 + y ** 2) * np.cos(2 * theta) - 8 * pf * (x + xof) * s
    return (-(x / np.tan(theta)) + (2 * np.sqrt(pf * (pf + pf * np.cos(2 * theta) - 2 * xof * s))
                                    - np.sqrt(np.clip(a, 0, None))) / (s * s * np.sqrt(2)))


def surface(pose, prm, x, y):
    """Height of the fitted dome at (x, y): pose = (x0, y0, z0, phi[, ax, ay]), prm = (xof, pf, theta)."""
    x0, y0, z0, phi = pose[:4]
    c, s = np.cos(phi), np.sin(phi)
    u = c * (x - x0) + s * (y - y0)
    v = -s * (x - x0) + c * (y - y0)
    z = z0 - oap_sag(u, v, *prm)
    if len(pose) > 4:
        z = z + pose[4] * (x - x0) + pose[5] * (y - y0)
    return z


def design(cfg):
    o = cfg["oap"]
    return float(o["xof_um"]), float(o["pf_um"]), float(o["theta_rad"])


def wrap_rad(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def fit_pose(x, y, z, prm, start, tilt, robust_um):
    """Pose (x0, y0, z0, phi[, ax, ay]) of the OAP with parameters prm fitted to the points."""
    p0 = list(start) + ([0.0, 0.0] if tilt else [])
    scale = [50, 50, 1, 0.05] + ([0.001, 0.001] if tilt else [])
    res = optimize.least_squares(lambda p: surface(p, prm, x, y) - z, p0, x_scale=scale,
                                 loss="soft_l1", f_scale=robust_um)
    return res.x, res


def fit_free(x, y, z, pose, prm, free_xof, robust_um):
    """Pose and (Pf, theta[, Xof]) fitted, started from the design fit. -> pose, (xof, pf, theta)."""
    xof, pf, th = prm
    n = len(pose)
    extra = [pf, th] + ([xof] if free_xof else [])
    lo = [-np.inf] * n + [0.5 * pf, th - 0.3] + ([xof - 3 * pf] if free_xof else [])
    hi = [np.inf] * n + [2.0 * pf, th + 0.3] + ([xof + 3 * pf] if free_xof else [])
    scale = [50, 50, 1, 0.05] + [0.001, 0.001] * (n > 4) + [10, 0.001] + ([10] if free_xof else [])

    def unpack(p):
        return p[:n], (p[n + 2] if free_xof else xof, p[n], p[n + 1])

    p0 = np.clip(np.r_[pose, extra], np.array(lo) + 1e-9, np.array(hi) - 1e-9)
    res = optimize.least_squares(lambda p: surface(unpack(p)[0], unpack(p)[1], x, y) - z, p0,
                                 bounds=(lo, hi), x_scale=scale, loss="soft_l1", f_scale=robust_um)
    return unpack(res.x)


# ---------------------------------------------------------------- pipeline steps

def find_mirror(s, cfg):
    """The coated mirror in the laser intensity (much brighter than the bare polymer): the largest
    bright patch inside the rim (Otsu threshold), its smallest enclosing rectangle. -> {centre (um),
    angle_deg (-45..45), size_um (along x, y), found: the size within oap.mirror_size_tol_pct of
    the design}, or None (no rim; an uncoated master)."""
    oc = cfg["oap"]
    if oc["rect_from"] != "intensity" or not np.isfinite(s["rim_radius"]):
        return None
    g = s["rgb"][..., 0].astype(np.float64)
    inside = radius_map(s, *s["rim_centre"]) < s["rim_radius"] - 20
    if inside.sum() < 1000 or np.ptp(g[inside]) == 0:
        return None
    m = ((g > threshold_otsu(g[inside])) & inside).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    (px, py), (w, h), a = cv2.minAreaRect(np.argwhere(lab == i)[:, ::-1].astype(np.float32))
    while a > 45:
        a, w, h = a - 90, h, w
    while a <= -45:
        a, w, h = a + 90, h, w
    w, h = w * s["sx"], h * s["sy"]
    wd, hd = oc["mirror_size_um"]
    tol = oc["mirror_size_tol_pct"] / 100
    return {"centre": ((px + 0.5) * s["sx"], (py + 0.5) * s["sy"]), "angle_deg": float(a), "size_um": (w, h),
            "found": bool(abs(w / wd - 1) <= tol and abs(h / hd - 1) <= tol)}


def rect_pose(s, cfg):
    """Centre and angle of the mirror rectangle: the mirror found in the intensity, else the rim
    centre and oap.mirror_angle_deg."""
    mir = s.get("mirror")
    if mir and mir["found"]:
        return mir["centre"], mir["angle_deg"]
    return s["rim_centre"], cfg["oap"]["mirror_angle_deg"]


def rect_mask(s, cfg):
    """The mirror rectangle (oap.mirror_size_um, width along x; see rect_pose) where the scan is
    reliable and inside the rim."""
    oc = cfg["oap"]
    if not np.isfinite(s["rim_radius"]):
        return np.zeros(s["z"].shape, bool)
    (mx, my), angle = rect_pose(s, cfg)
    x, y = grid(s)
    X, Y = np.meshgrid(x - mx, y - my)
    a = np.radians(angle)
    u = np.cos(a) * X + np.sin(a) * Y
    v = -np.sin(a) * X + np.cos(a) * Y
    w, h = oc["mirror_size_um"]
    inside = (np.abs(u) <= w / 2) & (np.abs(v) <= h / 2)
    return inside & s["reliable"] & (radius_map(s, *s["rim_centre"]) < s["rim_radius"] - oc["rect_rim_margin_um"])


def rect_corners(s, cfg):
    oc = cfg["oap"]
    (cx, cy), angle = rect_pose(s, cfg)
    a = np.radians(angle)
    w, h = oc["mirror_size_um"]
    pts = []
    for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        u, v = du * w / 2, dv * h / 2
        pts.append((cx + np.cos(a) * u - np.sin(a) * v, cy + np.sin(a) * u + np.cos(a) * v))
    return pts


def step_oap(s, cfg):
    oc = cfg["oap"]
    empty = {"oap": None, "oap_free": None, "rect_area": np.zeros(s["z"].shape, bool), "mirror": None}
    if not s["lens_found"]:
        return empty
    cx, cy = s["rim_centre"]
    r = radius_map(s, cx, cy)
    mirror = find_mirror(s, cfg)
    rect = rect_mask({**s, "mirror": mirror}, cfg)
    use = s["fit_area"] & (r < oc["fit_frac"] * s["aperture"])
    if oc["fit_in_rect"]:
        use = rect
    x, y, z = points(s, use, s["z"], int(oc["max_points"]))
    empty.update(mirror=mirror, rect_area=rect)
    if len(x) < 200:
        return empty
    prm = design(cfg)
    tilt = bool(oc["fit_tilt"])
    robust = float(oc["robust_um"])
    z0 = float(np.percentile(z, 99.5))
    phis = (np.radians(oc["rotation_deg"]) + np.radians(np.arange(0, 360, 45))) if oc["rotation_search"] \
        else [np.radians(oc["rotation_deg"])]
    # the rotation search on a few points, then the best start on all
    sub = slice(None, None, max(1, len(x) // 4000))
    best = None
    for phi in phis:
        p, res = fit_pose(x[sub], y[sub], z[sub], prm, [cx, cy, z0, phi], tilt, robust)
        if best is None or res.cost < best[1].cost:
            best = (p, res)
    pose, _ = fit_pose(x, y, z, prm, best[0][:4], tilt, robust)
    pose[3] = wrap_rad(pose[3])
    fpose, fprm = fit_free(x, y, z, pose, prm, bool(oc["free_xof"]), robust)
    fpose = np.array(fpose)
    fpose[3] = wrap_rad(fpose[3])
    out = {
        "oap": {"pose": tuple(pose), "prm": prm, "rms_nm": rms((z - surface(pose, prm, x, y)) * 1000)},
        "oap_free": {"pose": tuple(fpose), "prm": tuple(fprm), "rms_nm": rms((z - surface(fpose, fprm, x, y)) * 1000)},
        "rect_area": rect, "mirror": mirror,
    }
    return out


def step_shape(s, cfg):
    shape = s["z"].shape
    if s["oap"] is None:
        nan = np.full(shape, np.nan, np.float32)
        return {"residual": nan, "residual_design": nan.copy(), "zernike": {}, "midfreq": None,
                "compare_area": np.zeros(shape, bool)}
    area = s["fit_area"] | s["rect_area"]
    x, y = grid(s)
    X, Y = np.meshgrid(x, y)
    zz = s["z"][area].astype(np.float64)
    res = np.full(shape, np.nan, np.float32)
    res_d = np.full(shape, np.nan, np.float32)
    res[area] = (zz - surface(s["oap_free"]["pose"], s["oap_free"]["prm"], X[area], Y[area])) * 1000
    res_d[area] = (zz - surface(s["oap"]["pose"], s["oap"]["prm"], X[area], Y[area])) * 1000
    disk = s["fit_area"]
    res -= np.float32(np.nanmean(res[disk]))
    res_d -= np.float32(np.nanmean(res_d[disk]))
    cx, cy = s["rim_centre"]
    zc, mid = lens3d.zernike_split(s, res, disk, cx, cy, s["aperture"], cfg["zernike"]["n_max"])
    return {"residual": res, "residual_design": res_d, "zernike": zc, "midfreq": mid, "compare_area": area}


def image_metrics(s, cfg):
    m = lens3d.common_metrics(s, cfg)
    head = {k: m.pop(k) for k in list(m)[:list(m).index("residual_rms_nm")]}
    xof, pf, th = design(cfg)
    o, f = s["oap"], s["oap_free"]
    rect = s["rect_area"]
    oap = {
        "oap_pf_um": f["prm"][1] if f else np.nan,
        "pf_dev_pct": 100.0 * (f["prm"][1] - pf) / pf if f else np.nan,
        "oap_theta_mrad": 1000.0 * f["prm"][2] if f else np.nan,
        "theta_dev_mrad": 1000.0 * (f["prm"][2] - th) if f else np.nan,
        "oap_xof_um": f["prm"][0] if f else np.nan,
        "oap_rot_deg": float(np.degrees(o["pose"][3])) if o else np.nan,
        "vertex_dx_um": o["pose"][0] - s["rim_centre"][0] if o else np.nan,
        "vertex_dy_um": o["pose"][1] - s["rim_centre"][1] if o else np.nan,
        "design_fit_rms_nm": o["rms_nm"] if o else np.nan,
        "free_fit_rms_nm": f["rms_nm"] if f else np.nan,
    }
    mir = s.get("mirror")
    found = bool(mir and mir["found"])
    oap.update({
        "mirror_found": found,
        "mirror_dx_um": mir["centre"][0] - s["rim_centre"][0] if found else np.nan,
        "mirror_dy_um": mir["centre"][1] - s["rim_centre"][1] if found else np.nan,
        "mirror_angle_deg": mir["angle_deg"] if found else np.nan,
        "mirror_w_um": mir["size_um"][0] if found else np.nan,
        "mirror_h_um": mir["size_um"][1] if found else np.nan,
    })
    res, res_d = s["residual"], s["residual_design"]
    disk = s["fit_area"]
    shape = {
        "residual_rms_nm": m.pop("residual_rms_nm"), "residual_pv_nm": m.pop("residual_pv_nm"),
        "residual_rect_rms_nm": rms(np.where(rect, res, np.nan)), "residual_rect_pv_nm": pv(np.where(rect, res, np.nan)),
        "residual_design_rms_nm": rms(np.where(disk, res_d, np.nan)),
        "residual_design_rect_rms_nm": rms(np.where(rect, res_d, np.nan)),
        "rect_valid_pct": 100.0 * rect.sum() / max(1.0, np.prod(cfg["oap"]["mirror_size_um"]) / (s["sx"] * s["sy"])),
    }
    return {**head, **oap, **shape, **m}


def annotation_lines(s, cfg):
    m = s["metrics_row"]
    lines = [f"Pf {m['oap_pf_um']:.1f} um ({m['pf_dev_pct']:+.2f}% vs design), theta {m['oap_theta_mrad']:.1f} mrad "
             f"({m['theta_dev_mrad']:+.1f}), rotation {m['oap_rot_deg']:+.2f} deg",
             f"residual {m['residual_rms_nm']:.0f} nm rms (mirror {m['residual_rect_rms_nm']:.0f}), to design "
             f"{m['residual_design_rms_nm']:.0f}; colour scale +-{residual_range(s['residual'], cfg):.0f} nm",
             f"astig {m['astig_nm']:.0f}  coma {m['coma_nm']:.0f}  spherical {m['spherical_nm']:.0f} nm, "
             f"stitching {m['stitch_rms_nm']:.0f} nm rms"]
    return lines + master.annotation_lines(m, "d_pf_pct", "Pf")


def draw_rect(img, s, cfg, color=(0, 220, 255), thickness=1):
    if np.isfinite(s["rim_radius"]):
        pts = np.array([[int(round(px / s["sx"] - 0.5)), int(round(py / s["sy"] - 0.5))]
                        for px, py in rect_corners(s, cfg)], np.int32)
        import cv2
        cv2.polylines(img, [pts], True, color, thickness)
    if s.get("oap"):
        import cv2
        x0, y0 = s["oap"]["pose"][:2]
        c = (int(round(x0 / s["sx"] - 0.5)), int(round(y0 / s["sy"] - 0.5)))
        cv2.drawMarker(img, c, (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
    return img


def step_master(s, cfg):
    return master.step(s, cfg, STEPS, image_metrics)


def step_metrics(s, cfg):
    m = image_metrics(s, cfg)
    m.update(master.metrics(s, cfg, m, MASTER_DELTAS))
    s2 = {**s, "metrics_row": m}
    a = lens3d.build_analysis(s2, cfg, annotation_lines(s2, cfg), plots_rgb(s2, cfg),
                              draw=lambda img: draw_rect(img, s2, cfg))
    return {"metrics": m, "analysis": a}


STEPS = [
    ("load", lens3d.step_load),
    ("level", lens3d.step_level),
    ("lens", lens3d.step_lens),
    ("oap", step_oap),
    ("shape", step_shape),
    ("stitching", lens3d.step_stitching),
    ("defects", lens3d.step_defects),
    ("master", step_master),
    ("metrics", step_metrics),
]

# Compared with the master scan of the same device (see master.py): (results column, source column, kind)
MASTER_DELTAS = [
    ("master_pf_um", "oap_pf_um", "value"),
    ("d_pf_um", "oap_pf_um", "diff"),
    ("d_pf_pct", "oap_pf_um", "pct"),
    ("d_theta_mrad", "oap_theta_mrad", "diff"),
    ("d_rot_deg", "oap_rot_deg", "diff"),
    ("d_vertex_dx_um", "vertex_dx_um", "diff"),
    ("d_vertex_dy_um", "vertex_dy_um", "diff"),
    ("d_sag_um", "sag_um", "diff"),
    ("d_residual_rms_nm", "residual_rms_nm", "diff"),
    ("d_residual_rect_rms_nm", "residual_rect_rms_nm", "diff"),
    ("d_residual_design_rms_nm", "residual_design_rms_nm", "diff"),
    ("d_astig_nm", "astig_nm", "diff"),
    ("d_coma_nm", "coma_nm", "diff"),
]

METRICS = [
    Metric("oap_pf_um", "Fitted focal length Pf [um]", 0, 0, 1, enabled=False, follows="pf_dev_pct", decimals=1),
    Metric("pf_dev_pct", "|Pf deviation from design| [%]", 3, 6, 0.1, abs=True),
    Metric("theta_dev_mrad", "|Off-axis angle deviation| [mrad]", 10, 20, 0.5, abs=True),
    Metric("oap_rot_deg", "|OAP rotation in the scan| [deg]", 1, 2, 0.1, abs=True),
    Metric("residual_rms_nm", "Residual to fitted OAP rms [nm]", 150, 300, 10),
    Metric("residual_rect_rms_nm", "Residual in mirror rectangle rms [nm]", 150, 300, 10),
    Metric("residual_design_rms_nm", "Residual to design OAP rms [nm]", 400, 800, 10),
    Metric("astig_nm", "Astigmatism [nm]", 150, 300, 10),
    Metric("coma_nm", "Coma [nm]", 100, 200, 10),
    Metric("stitch_rms_nm", "Stitching pattern rms [nm]", 50, 100, 5),
    Metric("rim_roundness_um", "Rim roundness [um]", 15, 30, 1),
    Metric("bump_count", "Bumps", 30, 60, 1),
    Metric("pit_count", "Pits", 45, 70, 1),
    Metric("defect_max_nm", "Largest bump / pit [nm]", 10000, 25000, 500),
    Metric("d_pf_pct", "|Pf change vs master| [%]", 6, 8, 0.1, abs=True, enabled=False),
    *master.METRICS,
]


# ---------------------------------------------------------------- plots

def panel_profiles(a, s, cfg):
    """Residuals to the design and the free fit along the off-axis direction and across it, through the vertex."""
    o = s.get("oap")
    if not o:
        a.set_title("No OAP fit")
        return
    x0, y0, _, phi = o["pose"][:4]
    half = s["rim_radius"] - cfg["oap"]["rect_rim_margin_um"]
    t = np.arange(-half, half, min(s["sx"], s["sy"]))
    from scipy import ndimage
    for name, dx, dy, ls in (("along the off-axis direction", np.cos(phi), np.sin(phi), "-"),
                             ("across it", -np.sin(phi), np.cos(phi), "--")):
        px = (x0 + t * dx) / s["sx"] - 0.5
        py = (y0 + t * dy) / s["sy"] - 0.5
        for key, label, color in (("residual_design", "to design", "C3"), ("residual", "to free fit", "C0")):
            v = ndimage.map_coordinates(s[key].astype(np.float64), [py, px], order=0, mode="constant",
                                        cval=np.nan)
            a.plot(t, v, ls, color=color, lw=1, label=f"{label}, {name}")
    a.axhline(0, color="k", lw=0.8)
    a.set_xlabel("distance from the fitted vertex [um]")
    a.set_ylabel("residual [nm]")
    a.set_title("Residual profiles through the vertex")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)


def plots_rgb(s, cfg):
    """Residual profiles, radial residual, Zernike terms and the stitch tile (and the master comparison)."""
    fig, ax = lens3d.plot_grid(s)
    panel_profiles(ax[0, 0], s, cfg)
    if s["oap"] is not None:
        lens3d.panel_radial(ax[0, 1], s, *s["rim_centre"], "residual to fitted OAP")
    lens3d.panel_zernike(ax[1, 0], s)
    lens3d.panel_stitch(fig, ax[1, 1], s)
    fig.suptitle(s["name"])
    fig.tight_layout()
    return figure_rgb(fig)


# ---------------------------------------------------------------- tuning GUI

def v_fit_area(s, cfg):
    img = gui_steps.tint(height_rgb(s["z"]), ~s["fit_area"], (0, 0, 0), 0.6)
    if np.isfinite(s["rim_radius"]):
        cx, cy = s["rim_centre"]
        circle(img, s, cx, cy, cfg["oap"]["fit_frac"] * s["aperture"], (255, 255, 255), 2)
    return draw_rect(img, s, cfg, thickness=2)


def v_profiles(s, cfg):
    if "residual" not in s:
        s = {**s, **step_shape(s, cfg)}
    fig = Figure(figsize=(10, 5), dpi=90)
    panel_profiles(fig.subplots(), s, cfg)
    fig.tight_layout()
    return figure_rgb(fig)


def i_oap(s, cfg):
    o, f = s["oap"], s["oap_free"]
    if not o:
        return "No dome, no fit."
    xof, pf, th = design(cfg)
    x0, y0, z0, phi = o["pose"][:4]
    cx, cy = s["rim_centre"]
    lines = [f"Design fit (Xof {xof:.1f}, Pf {pf:.1f} um, theta {1000 * th:.2f} mrad): {o['rms_nm']:.0f} nm rms; "
             f"vertex {x0 - cx:+.1f}, {y0 - cy:+.1f} um from the rim centre, rotation {np.degrees(phi):+.2f} deg",
             f"Free fit: Pf {f['prm'][1]:.1f} um ({100 * (f['prm'][1] - pf) / pf:+.2f}%), theta {1000 * f['prm'][2]:.2f} "
             f"mrad ({1000 * (f['prm'][2] - th):+.2f}), Xof {f['prm'][0]:.1f} um: {f['rms_nm']:.0f} nm rms"]
    if len(o["pose"]) > 4:
        lines.append(f"Tilt x {100 * o['pose'][4]:+.4f} %, y {100 * o['pose'][5]:+.4f} %")
    mir = s.get("mirror")
    if mir and mir["found"]:
        mx, my = mir["centre"]
        lines.append(f"Mirror found in the intensity: {mir['size_um'][0]:.0f} x {mir['size_um'][1]:.0f} um, centre "
                     f"{mx - cx:+.1f}, {my - cy:+.1f} um from the rim centre, angle {mir['angle_deg']:+.2f} deg")
    else:
        lines.append("No mirror in the intensity (uncoated, or not the design size): the rectangle is centred on the rim"
                     + (f" (found {mir['size_um'][0]:.0f} x {mir['size_um'][1]:.0f} um)" if mir else ""))
    lines.append(f"Mirror rectangle (cyan): {s['rect_area'].sum()} usable pixels"
                 + ("; the fit uses only the rectangle" if cfg["oap"]["fit_in_rect"] else ""))
    return "\n".join(lines)


def v_residual_design(s, cfg):
    return residual_rgb(s["residual_design"], (gray01(s["z"]) * 0.6).astype(np.uint8),
                        residual_range(s["residual_design"], cfg))


def v_residual(s, cfg):
    return draw_rect(lens3d.v_residual(s, cfg), s, cfg)


def i_shape(s, cfg):
    zc = s["zernike"]
    if not zc:
        return "No dome, no residual."
    disk, rect = s["fit_area"], s["rect_area"]
    res, res_d = s["residual"], s["residual_design"]
    mag = lambda *js: lens3d.zernike_mag(zc, *js)
    return (f"Residual to the free fit: {rms(np.where(disk, res, np.nan)):.0f} nm rms on the disk, "
            f"{rms(np.where(rect, res, np.nan)):.0f} in the mirror rectangle "
            f"(PV {pv(np.where(rect, res, np.nan)):.0f} nm, 0.1-99.9 percentile)\n"
            f"Residual to the design fit: {rms(np.where(disk, res_d, np.nan)):.0f} nm rms on the disk, "
            f"{rms(np.where(rect, res_d, np.nan)):.0f} in the mirror rectangle\n"
            f"Astigmatism {mag(5, 6):.0f} nm, coma {mag(7, 8):.0f}, trefoil {mag(9, 10):.0f}, "
            f"spherical {abs(zc.get(11, np.nan)):.0f}\n"
            f"Without the Zernike terms: {rms(s['midfreq']):.0f} nm rms (stitching, defects, noise)")


def master_lines(s, cfg, rm):
    f = s.get("oap_free")
    if not f:
        return []
    pf, mpf = f["prm"][1], rm.get("oap_pf_um", np.nan)
    th, mth = 1000 * f["prm"][2], rm.get("oap_theta_mrad", np.nan)
    return [f"Pf {pf:.1f} um, master {mpf:.1f} um: {pf - mpf:+.1f} um ({100 * (pf - mpf) / mpf:+.2f}%)",
            f"theta {th:.2f} mrad, master {mth:.2f}: {th - mth:+.2f} mrad; rotation "
            f"{np.degrees(s['oap']['pose'][3]):+.2f} deg, master {rm.get('oap_rot_deg', np.nan):+.2f}",
            f"Master residual to its fitted OAP {rm.get('residual_rms_nm', np.nan):.0f} nm rms "
            f"(mirror {rm.get('residual_rect_rms_nm', np.nan):.0f}), to design {rm.get('residual_design_rms_nm', np.nan):.0f}"]


def i_metrics(s, cfg):
    return gui_steps.format_metrics(s["metrics"], [
        "oap_pf_um", "pf_dev_pct", "oap_theta_mrad", "theta_dev_mrad", "oap_xof_um", "oap_rot_deg",
        "vertex_dx_um", "vertex_dy_um", "mirror_found", "mirror_dx_um", "mirror_dy_um", "mirror_angle_deg",
        "design_fit_rms_nm", "free_fit_rms_nm", "lens_diameter_um",
        "rim_roundness_um", "sag_um", "residual_rms_nm", "residual_rect_rms_nm", "residual_design_rms_nm",
        "residual_design_rect_rms_nm", "astig_nm", "coma_nm", "trefoil_nm", "spherical_nm", "midfreq_rms_nm",
        "stitch_rms_nm", "bump_count", "pit_count", "defect_max_nm", "tilt_x_pct", "tilt_y_pct", "corner_rms_um",
        "cal_source", *master.SUMMARY_COLUMNS, "master_pf_um", "d_pf_um", "d_pf_pct", "d_theta_mrad", "d_rot_deg",
        "d_residual_rms_nm", "d_residual_rect_rms_nm"])


def step_ui():
    base = {u.key: u for u in lens3d.step_ui()}
    load, level, lens = base["load"], base["level"], base["lens"]
    level = StepUI(level.key, level.title, level.text,
                   [P(("level", "corner_radius_um"), "Corners from radius [um]", 800, 2500, 10,
                      "Distance from the scan centre beyond which the surface counts as corner."),
                    P(("level", "clip_sigma"), "Clip [sigma]", 1, 6, 0.5)], level.views, level.info)
    lens = StepUI("lens", "Find the dome",
                  "The apex is the highest point near the centre; along 360 rays from it, the rim (the "
                  "bottom of the recess around the dome) is the lowest point (yellow), and a circle is "
                  "fitted to them (white). The analysed disk (magenta) ends a margin inside the rim, where "
                  "the surface gets too steep to measure well.",
                  [P(("lens", "rim_search_um", 0), "Rim search from [um]", 200, 2000, 10),
                   P(("lens", "rim_search_um", 1), "Rim search to [um]", 500, 2500, 10),
                   P(("lens", "edge_margin_um"), "Margin inside rim [um]", 0, 500, 10),
                   P(("lens", "apex_exclude_um"), "Leave out apex disk [um]", 0, 500, 5),
                   P(("lens", "apex_smooth_um"), "Smoothing to find the apex [um]", 0, 200, 5,
                     "So that a tall particle on the dome isn't taken for its apex.")],
                  lens.views, lens.info)
    return [
        load, level, lens,
        StepUI(
            "oap", "Fit the off-axis parabola",
            "The design OAP (project.yaml oap: Xof, Pf, theta) is fitted to the dome within the fit fraction "
            "of the analysed disk: first only its vertex position, height and rotation in the scan (the "
            "design fit; from the start rotation, and with the search on also from 7 more 45 degree steps), then "
            "the focal length Pf and the off-axis angle theta too (the free fit). Xof is nearly the same "
            "as a shift of the vertex, so it stays at the design value unless 'Free Xof' is on. The map is "
            "leveled on the corners already, and a tilt is nearly the same as a shift, so the tilt is only "
            "fitted on request. The cyan rectangle is the mirror (project.yaml mirror size), placed on the "
            "bright coated patch of the laser intensity if there is one of about that size (else centred on "
            "the rim); the magenta cross is the fitted vertex.",
            [P(("oap", "fit_frac"), "Fit to fraction of disk", 0.2, 1.0, 0.05),
             P(("oap", "rotation_deg"), "Start rotation [deg]", -180, 180, 1),
             P(("oap", "rotation_search"), "Search the rotation (0/1)", 0, 1, 1),
             P(("oap", "free_xof"), "Free Xof (0/1)", 0, 1, 1),
             P(("oap", "fit_in_rect"), "Fit in the mirror rectangle only (0/1)", 0, 1, 1,
               "Off: the disk (coated and bare parts; the coating is ~0.2 um thick)."),
             P(("oap", "mirror_size_tol_pct"), "Mirror size tolerance [%]", 1, 50, 1,
               "The bright patch in the intensity is the mirror if its size is this close to the design."),
             P(("oap", "fit_tilt"), "Fit tilt (0/1)", 0, 1, 1),
             P(("oap", "robust_um"), "Outlier scale [um]", 0.05, 5, 0.05,
               "Points further off than this count less (dirt, defects)."),
             P(("oap", "mirror_angle_deg"), "Mirror rectangle angle [deg]", -45, 45, 0.5)],
            {"Fit area": v_fit_area, "Residual profiles": v_profiles},
            i_oap),
        StepUI(
            "shape", "Residual to the OAP",
            "Height difference to the free fit (red above, blue below), on the analysed disk and in the "
            "mirror rectangle, and to the design fit. Zernike polynomials over the disk split the residual "
            "into astigmatism, coma, trefoil, spherical aberration and the rest (stitching, defects, noise).",
            [P(("zernike", "n_max"), "Zernike up to order", 2, 10, 1),
             P(("output", "residual_range_nm"), "Colour scale [nm] (0 = auto)", 0, 5000, 50)],
            {"Residual to the free fit": v_residual,
             "Residual to the design": v_residual_design,
             "Without Zernike terms": lens3d.v_midfreq,
             "Plots": lambda s, c: plots_rgb(s, c)},
            i_shape),
        base["stitching"],
        base["defects"],
        master.step_ui("mirror", "focal length, off-axis angle, rotation and residuals", master_lines),
        StepUI(
            "metrics", "Results",
            "Per-mirror numbers, as written to results.csv by 'Run on all images'. The result image shows "
            "the residual to the fitted OAP with the defects outlined (black = bump, white = pit), the "
            "mirror rectangle (cyan) and the vertex (magenta).",
            [],
            {"Result": gui_steps.v_classes,
             "Plots": lambda s, c: s["analysis"].plots},
            i_metrics),
    ]

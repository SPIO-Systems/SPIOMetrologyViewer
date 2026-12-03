"""The off-axis parabola fit (oap3d.py) and the comparison with a master scan (master.py), on made-up
height maps: an OAP dome with a known position, rotation and focal length, a sphere, and a plate made
from a master by a known shift, rotation and height scale."""
import numpy as np
import pytest
import yaml

from spiometrologyviewer import io, lens3d, master, measurements, oap3d, tuning

XOF, PF, TH = 2411.54, 3507.72, -0.32914   # 17013_2 design, um / rad
PX = 5.0                                   # um per pixel of the made-up maps
N = 440                                    # pixels per side (2.2 mm)
CENTRE = (N * PX / 2, N * PX / 2)


def cfg_oap():
    return {"oap": {"xof_um": XOF, "pf_um": PF, "theta_rad": TH, "mirror_size_um": [1213, 1630],
                    "mirror_angle_deg": 0.0, "rect_rim_margin_um": 30, "rect_from": "intensity", "mirror_size_tol_pct": 15,
                    "fit_in_rect": False, "fit_frac": 0.9, "rotation_deg": 0.0,
                    "rotation_search": True, "free_xof": False, "fit_tilt": False, "robust_um": 0.5,
                    "max_points": 30000},
            "zernike": {"n_max": 4}, "master": dict(master.DEFAULTS)}


def state(z, rim_radius=1000.0, margin=100.0):
    """The pipeline state after lens3d's load / level / lens steps, for a made-up map."""
    ny, nx = z.shape
    s = {"name": "X_P2_007_G001", "z": z.astype(np.float32), "rgb": np.zeros(z.shape + (3,), np.uint8), "z_raw": z.astype(np.float32),
         "reliable": np.isfinite(z), "sx": PX, "sy": PX, "rim_centre": CENTRE, "rim_radius": rim_radius,
         "aperture": rim_radius - margin, "lens_found": True}
    r = lens3d.radius_map(s, *CENTRE)
    s["fit_area"] = s["reliable"] & (r < s["aperture"])
    return s


def xy():
    x = (np.arange(N) + 0.5) * PX
    return np.meshgrid(x, x)


def oap_map(x0, y0, z0, phi, pf=PF, th=TH, noise_nm=0.0, seed=0):
    X, Y = xy()
    z = oap3d.surface((x0, y0, z0, phi), (XOF, pf, th), X, Y)
    return z + np.random.default_rng(seed).normal(0, noise_nm / 1000, z.shape)


def test_sag_matches_the_design_formula():
    assert oap3d.oap_sag(0.0, 0.0, XOF, PF, TH) == pytest.approx(0.0, abs=1e-9)
    h = 1.0   # local radii of curvature at the vertex, from the formula in mm: 8.29 and 7.42 mm
    s = lambda x, y: oap3d.oap_sag(x, y, XOF, PF, TH)
    rx = 1 / ((s(h, 0) - 2 * s(0, 0) + s(-h, 0)) / h ** 2)
    ry = 1 / ((s(0, h) - 2 * s(0, 0) + s(0, -h)) / h ** 2)
    assert rx == pytest.approx(8290, rel=2e-3)
    assert ry == pytest.approx(7417, rel=2e-3)
    assert s(1200.0, 0) == pytest.approx(84.5, abs=0.5)   # the formula in mm gave 0.0845 at x = 1.2
    assert s(-1200.0, 0) == pytest.approx(89.7, abs=0.5)


def test_fit_recovers_pose_and_focal_length():
    cfg = cfg_oap()
    x0, y0, phi = CENTRE[0] + 40, CENTRE[1] - 25, np.radians(1.5)
    s = state(oap_map(x0, y0, 10.0, phi, pf=PF * 1.01, noise_nm=20))
    s.update(oap3d.step_oap(s, cfg))
    s.update(oap3d.step_shape(s, cfg))
    f = s["oap_free"]
    assert f["prm"][1] == pytest.approx(PF * 1.01, rel=2e-3)
    assert f["prm"][2] == pytest.approx(TH, abs=2e-3)
    assert f["pose"][0] == pytest.approx(x0, abs=5)
    assert f["pose"][1] == pytest.approx(y0, abs=5)
    assert np.degrees(s["oap"]["pose"][3]) == pytest.approx(1.5, abs=0.2)
    assert f["rms_nm"] < 30
    assert s["oap"]["rms_nm"] > 100          # the design Pf doesn't fit a 1 % longer one
    m = oap3d.image_metrics({**s, **_no_defects(s)}, cfg)
    assert m["pf_dev_pct"] == pytest.approx(1.0, abs=0.2)
    assert m["residual_rect_rms_nm"] < 30
    assert m["residual_design_rms_nm"] > 100


def test_fit_finds_a_turned_mirror():
    cfg = cfg_oap()
    s = state(oap_map(*CENTRE, 5.0, np.radians(178.0), noise_nm=10))
    s.update(oap3d.step_oap(s, cfg))
    assert abs(np.degrees(s["oap"]["pose"][3])) == pytest.approx(178.0, abs=0.3)
    assert s["oap"]["rms_nm"] < 20


def _no_defects(s):
    return {"stitch": None, "objects": [], "cal": {"x_pct": 100, "y_pct": 100, "z_pct": 100, "source": "test"},
            "tilt": (0.0, 0.0), "corner_rms_um": 0.0, "rim_roundness": 0.0, "sag": 60.0}


def test_master_comparison_recovers_shift_rotation_and_scale():
    cfg = cfg_oap()
    X, Y = xy()
    # the master: an OAP dome with a small bump; its map covers the same grid
    zm = oap_map(*CENTRE, 8.0, 0.0) + 0.3 * np.exp(-((X - 900) ** 2 + (Y - 1300) ** 2) / (2 * 60 ** 2))
    ref = {"name": "X_M2_007_G001", "z": zm.astype(np.float32), "valid": np.ones(zm.shape, bool), "sx": PX,
           "sy": PX, "centre": CENTRE, "aperture": 900.0, "metrics": {}}
    # the plate: 0.98 x the master seen through a shift of (3, -2) um and a turn of 0.2 degrees, + piston
    d, rot, k = (3.0, -2.0), np.radians(0.2), 0.98
    u, v = X - CENTRE[0], Y - CENTRE[1]
    xm = CENTRE[0] + d[0] + np.cos(rot) * u - np.sin(rot) * v
    ym = CENTRE[1] + d[1] + np.sin(rot) * u + np.cos(rot) * v
    from scipy import ndimage
    zp = k * ndimage.map_coordinates(zm, [ym / PX - 0.5, xm / PX - 0.5], order=3, mode="nearest") + 1.5
    s = state(zp)
    s["compare_area"] = s["fit_area"]
    cmp = master.compare(s, cfg, ref)
    assert cmp["scale"] == pytest.approx(k, abs=1e-3)
    # reported as the plate against the master: the opposite of the made-up mapping
    assert cmp["dx"] == pytest.approx(-d[0], abs=0.5)
    assert cmp["dy"] == pytest.approx(-d[1], abs=0.5)
    assert cmp["rot_deg"] == pytest.approx(-0.2, abs=0.02)
    assert cmp["rms_nm"] < 30   # interpolation only: the bump moved with the rest
    m = master.metrics({**s, "master_ref": {**ref, "metrics": {"oap_pf_um": 3500.0}}, "master_cmp": cmp}, {"_master": {"key": "M2/3D profile"}},
                       {"oap_pf_um": 3535.0}, oap3d.MASTER_DELTAS[:3])
    assert m["master_image"] == "X_M2_007_G001"
    assert m["d_pf_um"] == pytest.approx(35.0)
    assert m["d_pf_pct"] == pytest.approx(1.0)
    assert m["height_vs_master_pct"] == pytest.approx(-2.0, abs=0.1)


def test_sphere_path_unchanged():
    """lens3d's sphere fit and residual still work after the split into shared pieces."""
    R = 16000.0
    X, Y = xy()
    z = np.sqrt(R ** 2 - (X - CENTRE[0]) ** 2 - (Y - CENTRE[1]) ** 2) - R + 50
    s = state(z)
    cfg = {"sphere": {"fit_frac": 0.9, "fractions": [0.5, 1.0]}, "zernike": {"n_max": 4}}
    s.update(lens3d.step_sphere(s, cfg))
    s.update(lens3d.step_shape(s, cfg))
    assert s["sphere"][3] == pytest.approx(R, rel=1e-4)
    assert lens3d.rms(s["residual"]) < 1
    assert s["compare_area"].sum() == s["fit_area"].sum()


def test_master_injected_into_config_but_never_saved(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "p4.yaml").write_text("analysis: lens3d\nbin_px: 4\n")
    (tmp_path / "configs" / "m4.yaml").write_text("analysis: lens3d\ninput:\n  image_glob: '*_M4_*.lext'\n")
    (tmp_path / "measurements.yaml").write_text(yaml.safe_dump({
        "P4": {"3D profile": {"images": "P4/*", "config": "configs/p4.yaml", "tolerances": "tol/p4.yaml",
                              "output": "output/P4", "master": "M4/3D profile"}},
        "M4": {"3D profile": {"images": "Master4/*", "config": "configs/m4.yaml", "tolerances": "tol/m4.yaml",
                              "output": "output/M4"}}}))
    (tmp_path / "project.yaml").write_text("name: X\nmeasurements: .\nplates: [P4]\n")   # M4 not shown
    plates = measurements.load(tmp_path / "measurements.yaml")
    assert list(plates) == ["P4"]
    cfg = plates["P4"][0].load_config()
    assert cfg["_master"]["images"] == "Master4/*"
    assert cfg["_master"]["glob"] == "*_M4_*.lext"
    assert cfg["_master"]["cache"].endswith("master_cache")
    assert cfg["master"] == master.DEFAULTS
    io.save_config(tmp_path / "saved.yaml", cfg, template=tmp_path / "configs" / "p4.yaml")
    assert "_master" not in yaml.safe_load((tmp_path / "saved.yaml").read_text())
    other = dict(cfg)
    other["_master"] = {**cfg["_master"], "base": "/elsewhere"}   # another PC: the same tuning
    assert tuning._key(cfg) == tuning._key(other)


def test_master_has_its_own_nominal_roc(tmp_path):
    """lens.master_roc_um: the master type and the master scan analysed for a plate use it, the plate
    keeps lens.nominal_roc_um; the change of R is judged against the design ratio."""
    (tmp_path / "configs").mkdir()
    for n in ("p4", "m4"):
        (tmp_path / "configs" / f"{n}.yaml").write_text("analysis: lens3d\nnominal_roc_um: 1\n")
    (tmp_path / "measurements.yaml").write_text(yaml.safe_dump({
        "P4": {"3D profile": {"images": "P4/*", "config": "configs/p4.yaml", "tolerances": "tol/p4.yaml",
                              "output": "output/P4", "master": "M4/3D profile"}},
        "M4": {"3D profile": {"images": "Master4/*", "config": "configs/m4.yaml", "tolerances": "tol/m4.yaml",
                              "output": "output/M4"}}}))
    (tmp_path / "project.yaml").write_text("name: X\nmeasurements: .\nplates: [P4, M4]\n"
                                           "lens:\n  nominal_roc_um: 16198\n  master_roc_um: 15546\n")
    plates = measurements.load(tmp_path / "measurements.yaml")
    p4, m4 = plates["P4"][0], plates["M4"][0]
    assert m4.is_master and not p4.is_master
    cfg = p4.load_config()
    assert cfg["nominal_roc_um"] == 16198
    assert m4.load_config()["nominal_roc_um"] == 15546
    assert master.master_config(cfg)["nominal_roc_um"] == 15546
    assert "_master" not in master.master_config(cfg)
    assert list(p4.project.design_paths("lens3d", master=True).values()) == [15546]
    m = {"master_image": "M4_007", "d_roc_pct": 100 * (16198 / 15546 - 1) + 0.5}
    d = lens3d.design_ratio_metrics(m, cfg)
    assert d["d_roc_design_pct"] == pytest.approx(4.194, abs=1e-3)
    assert d["d_roc_vs_design_pct"] == pytest.approx(0.5 * 15546 / 16198, abs=1e-6)
    assert lens3d.design_ratio_metrics({"master_image": ""}, cfg) == {}


def test_find_master_scan_by_device(tmp_path):
    folder = tmp_path / "Master2" / "1.Generation"
    folder.mkdir(parents=True)
    for d in (6, 7, 8):
        (folder / f"X_M2_{d:03d}_G001.lext").write_bytes(b"")
    cfg = {"_master": {"base": str(tmp_path), "images": "Master2/*", "glob": "*_M2_*.lext", "cache": ""}}
    assert master.find_scan(cfg, "X_P2_coated_007_G001").name == "X_M2_007_G001.lext"
    assert master.find_scan(cfg, "X_P2_coated_009_G001") is None
    assert master.find_scan({}, "X_P2_coated_007_G001") is None


def test_mirror_rectangle_found_in_the_intensity():
    """A bright 1213 x 1630 um patch 80 um off the rim centre, turned 1 degree: the rectangle sits on it;
    without it (an uncoated master) the rectangle is centred on the rim."""
    cfg = cfg_oap()
    s = state(oap_map(*CENTRE, 5.0, 0.0))
    X, Y = xy()
    a = np.radians(1.0)
    u = np.cos(a) * (X - CENTRE[0] + 80) + np.sin(a) * (Y - CENTRE[1] - 60)
    v = -np.sin(a) * (X - CENTRE[0] + 80) + np.cos(a) * (Y - CENTRE[1] - 60)
    bright = (np.abs(u) <= 1213 / 2) & (np.abs(v) <= 1630 / 2) & (lens3d.radius_map(s, *CENTRE) < 990)
    s["rgb"] = np.repeat(np.where(bright, 200, 60).astype(np.uint8)[..., None], 3, axis=2)
    s.update(oap3d.step_oap(s, cfg))
    mir = s["mirror"]
    assert mir["found"]
    assert mir["centre"][0] - CENTRE[0] == pytest.approx(-80, abs=PX)
    assert mir["centre"][1] - CENTRE[1] == pytest.approx(60, abs=PX)
    assert mir["angle_deg"] == pytest.approx(1.0, abs=0.3)
    assert (s["rect_area"] & ~bright).sum() < 0.03 * s["rect_area"].sum()
    s["rgb"][:] = 60
    s.update(oap3d.step_oap(s, cfg))
    assert s["mirror"] is None or not s["mirror"]["found"]
    rr, cc = np.nonzero(s["rect_area"])
    assert ((cc.min() + cc.max() + 1) / 2 * PX) == pytest.approx(CENTRE[0], abs=2 * PX)


def _full_state(tmp_path, z, module, cfg):
    """A made-up map run through the steps after load / level / lens, as the tuning GUI would have it."""
    s = state(z)
    s.update({"path": tmp_path / "X_P2_007_G001.lext", "corner": np.zeros(z.shape, bool),
              "corner_used": np.zeros(z.shape, bool), "file_px": (PX, PX), "rim_pts": (np.array([]), np.array([])),
              "rgb": np.zeros(z.shape + (3,), np.uint8), **_no_defects(s)})
    s.pop("stitch")
    start = [k for k, _ in module.STEPS].index("lens") + 1
    for _, fn in module.STEPS[start:]:
        s = {**s, **fn(s, cfg)}
    return s


@pytest.mark.parametrize("with_master", [False, True])
def test_every_view_draws(tmp_path, with_master):
    cfg = {**cfg_oap(), "stitching": {"period_um": 500, "bins": 8, "remove": False},
           "defect": {"window_um": 60, "min_height_nm": 150, "min_area_um2": 50},
           "output": {"residual_range_nm": 0}, "lens": {"apex_exclude_um": 0},
           "calibration": {"x_pct": 100, "y_pct": 100, "z_pct": 100}, "bin_px": 1}
    z = oap_map(*CENTRE, 5.0, 0.0, noise_nm=10)
    if with_master:
        folder = tmp_path / "Master2" / "g"
        folder.mkdir(parents=True)
        (folder / "X_M2_007_G001.lext").write_bytes(b"")
        cfg["_master"] = {"key": "M2/3D profile", "base": str(tmp_path), "images": "Master2/*",
                          "glob": "*_M2_*.lext", "cache": str(tmp_path / "cache")}
        ref = {"name": "X_M2_007_G001", "z": z.astype(np.float32), "valid": np.ones(z.shape, bool), "sx": PX, "sy": PX,
               "centre": CENTRE, "aperture": 900.0, "metrics": {"oap_pf_um": 3500.0}}
        orig = master.analyse
        master.analyse = lambda *a, **k: ref
    try:
        s = _full_state(tmp_path, z, oap3d, cfg)
    finally:
        if with_master:
            master.analyse = orig
    assert ("master_image" in s["metrics"]) == with_master
    for ui in oap3d.step_ui():
        if ui.key in ("load", "level"):
            continue
        for name, view in ui.views.items():
            img = view(s, cfg)
            assert img.ndim == 3 and img.dtype == np.uint8, (ui.key, name)
        if ui.info:
            assert isinstance(ui.info(s, cfg), str)

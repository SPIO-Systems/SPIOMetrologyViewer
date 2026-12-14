"""T4 lens (templates): particles and defects on the lens surface.

One LEXT laser-intensity image per device (grey, 1 um/px), the round lens filling the image with a
thin bright ring near its edge, as on P2 without mirror. The lens is found as there, but only to
know what to analyse: no centring or offset numbers. The images are stitched from 2 x 2 tiles (a
seam through the centre), have concentric rings at the apex and are grainy in the dark outer zone,
so the background is a median (it follows the seam's step) and the dark threshold adapts to the
local noise.
"""
import cv2
import numpy as np
from skimage import measure, morphology

from . import classify as rules, features, gui_steps
from .gui_steps import P, StepUI, outline, tint
from .pipeline import Analysis, step_lens_region
from .wafer import Metric

CLASSES = ("particle", "fibre", "large_defect")
MAD_TO_SIGMA = 1.2533   # mean absolute deviation -> standard deviation (normal noise)


# ---------------------------------------------------------------- helpers

def _masked_mean(img, mask, sigma):
    m = mask.astype(np.float32)
    return cv2.GaussianBlur(img * m, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(m, (0, 0), sigma), 1e-3)


def flatten_median(gray, region, cfg):
    """(ratio, background): the background is a median over `illumination.median_um`, smoothed by
    `blur_um`. Outside `region` the image is first replaced by the region's local mean, so the
    bright ring and the dark rim don't leak into the background along the edge."""
    px = cfg["um_per_px"]
    ic = cfg["illumination"]
    g = gray.astype(np.float32)
    if not region.any():
        return np.ones_like(g), np.maximum(g, 1.0)
    k = max(int(ic["median_um"] / px) | 1, 3)
    filled = np.where(region, g, _masked_mean(g, region, k / 2))
    bg = cv2.medianBlur(np.clip(filled, 0, 255).astype(np.uint8), k).astype(np.float32)
    if ic["blur_um"] > 0:
        bg = cv2.GaussianBlur(bg, (0, 0), ic["blur_um"] / px)
    bg = np.maximum(bg, 1.0)
    return np.where(region, g / bg, 1.0).astype(np.float32), bg


def noise_map(ratio, region, cfg):
    """Local noise of the flattened image (standard deviation of ratio around 1)."""
    win = max(int(cfg["dark"]["noise_window_um"] / cfg["um_per_px"]) | 1, 3)
    m = region.astype(np.float32)
    dev = np.abs(ratio - 1.0) * m
    n = np.maximum(cv2.boxFilter(m, -1, (win, win)), 1e-3)
    return (MAD_TO_SIGMA * cv2.boxFilter(dev, -1, (win, win)) / n).astype(np.float32)


def thresholds(noise, cfg):
    """(core, grow) threshold maps: the fixed levels, lowered where the image is noisy."""
    d = cfg["dark"]
    core = np.minimum(d["t_ratio"], 1.0 - d["k_noise"] * noise)
    grow = np.minimum(d["t_ratio_low"], 1.0 - d["k_noise_low"] * noise)
    return core, grow


def detect_dark(ratio, valid, noise, cfg):
    """Cores clearly darker than the background and the noise, grown into touching fainter pixels.
    Holes up to `fill_holes_um2` are filled: a pit or flake often shows only its dark outline, which
    would otherwise look like a thin curved fibre."""
    d = cfg["dark"]
    core_t, grow_t = thresholds(noise, cfg)
    core = morphology.remove_small_objects((ratio < core_t) & valid, max_size=d["min_area_px"] - 1)
    lab = measure.label(((ratio < grow_t) & valid) | core, connectivity=2)
    keep = np.unique(lab[core])
    dark = np.isin(lab, keep[keep > 0])
    holes = int(d.get("fill_holes_um2", 0) / cfg["um_per_px"] ** 2)
    if holes > 0:
        dark = morphology.remove_small_holes(dark, max_size=holes) & valid
    return dark


def classify(o, cfg):
    c = cfg["classify"]
    if rules.classify_dark(o, {"classify": {**c, "unknown_max_solidity": 0}}) == "fibre":
        return "fibre"
    if o["eq_diam_um"] >= c["large_min_diam_um"] or o["feret_um"] >= c["large_min_length_um"]:
        return "large_defect"
    return "particle"


# ---------------------------------------------------------------- pipeline steps

def step_load(s, cfg):
    rgb = s["raw"]
    return {"rgb": rgb, "gray": rgb[..., 0].astype(np.float32), "overlay": np.zeros(rgb.shape[:2], bool)}


def step_region(s, cfg):
    out = step_lens_region(s, cfg)
    lens = out["lens"]
    apex = np.zeros(s["gray"].shape, bool)
    r = cfg["lens"]["apex_exclude_um"] / cfg["um_per_px"]
    centre = lens.ring_centre if np.all(np.isfinite(lens.ring_centre)) else lens.centre
    if r > 0 and np.all(np.isfinite(centre)):
        a = np.zeros(apex.shape, np.uint8)
        cv2.circle(a, tuple(int(round(v)) for v in centre), int(round(r)), 1, -1)
        apex = a > 0
    out["apex"] = apex
    out["valid"] = out["valid"] & ~apex
    out["inner"] = out["inner"] & ~apex
    return out


def step_lighting(s, cfg):
    region = s["mirror"].polygon
    ratio, bg = flatten_median(s["gray"], region, cfg)
    return {"ratio": ratio, "bg": bg, "noise": noise_map(ratio, region, cfg),
            "saturated": (s["gray"] >= cfg["saturation_level"]) & s["valid"]}


def step_dark(s, cfg):
    return {"dark": detect_dark(s["ratio"], s["valid"], s["noise"], cfg)}


def step_classify(s, cfg):
    lab = measure.label(s["dark"], connectivity=2).astype(np.int32)
    objects = features.blob_features(lab, s["ratio"], s["rgb"], s["bg"], s["mirror"], s["saturated"], s["inner"], cfg)
    for o in objects:
        o["class"] = classify(o, cfg)
        o["chip_depth_um"] = np.nan
    a = Analysis(s["name"], s["rgb"], s["mirror"], s["inner"], s["edge_band"], s["saturated"], lab, objects,
                 um_per_px=cfg["um_per_px"], classes=CLASSES)
    return {"analysis": a}


def image_metrics(s, cfg):
    px = cfg["um_per_px"]
    a = s["analysis"]
    inner_n, edge_n = a.inner.sum(), a.edge_band.sum()
    dirt = a.objects_lab > 0
    by = {c: [o for o in a.objects if o["class"] == c] for c in CLASSES}

    def pct(region, n):
        return 100.0 * (dirt & region).sum() / n if n else np.nan

    def noise(region):
        return float(np.median(s["noise"][region])) if region.any() else np.nan

    lens = {k: v for k, v in s["alignment"].items() if k in ("lens_found", "lens_diameter_um", "lens_ring_diameter_um")}
    return {
        "image": a.name,
        "um_per_px": px,
        **lens,
        "analysed_area_mm2": (inner_n + edge_n) * px * px / 1e6,
        "dirt_coverage_inner_pct": pct(a.inner, inner_n),
        "dirt_coverage_edge_pct": pct(a.edge_band, edge_n),
        "dirt_coverage_total_pct": pct(a.inner | a.edge_band, inner_n + edge_n),
        "particle_count": len(by["particle"]),
        "particle_max_diam_um": max((o["eq_diam_um"] for o in by["particle"]), default=0.0),
        "fibre_count": len(by["fibre"]),
        "fibre_max_length_um": max((o["length_um"] for o in by["fibre"]), default=0.0),
        "large_defect_count": len(by["large_defect"]),
        "large_defect_max_um": max((o["feret_um"] for o in by["large_defect"]), default=0.0),
        "noise_inner": noise(a.inner),
        "noise_edge": noise(a.edge_band),
    }


def step_metrics(s, cfg):
    return {"metrics": image_metrics(s, cfg)}


STEPS = [
    ("load", step_load),
    ("lens_region", step_region),
    ("lighting", step_lighting),
    ("dark", step_dark),
    ("classify", step_classify),
    ("metrics", step_metrics),
]

# Provisional: first defaults, to be set from the spread of the template wafers.
METRICS = [
    Metric("dirt_coverage_inner_pct", "Dirt coverage inner [%]", 0.1, 0.5, 0.01),
    Metric("dirt_coverage_edge_pct", "Dirt coverage edge [%]", 0.5, 2, 0.05),
    Metric("particle_count", "Particle count", 10, 30, 1),
    Metric("particle_max_diam_um", "Largest particle [um]", 20, 40, 1),
    Metric("fibre_max_length_um", "Longest fibre / scratch [um]", 50, 100, 5),
    Metric("large_defect_count", "Large defects", 0, 2, 1),
]


# ---------------------------------------------------------------- tuning GUI

def v_region(s, cfg):
    img = gui_steps.v_lens_region(s, cfg)
    return tint(img, s["apex"], gui_steps.MAGENTA, 0.35)


def i_region(s, cfg):
    lines = gui_steps.i_lens_region(s, cfg).split("\n")
    return "\n".join(line for line in lines if not line.startswith("Outer edge"))   # no centring numbers


def v_noise(s, cfg):
    poly = s["mirror"].polygon
    hi = max(float(np.percentile(s["noise"][poly], 99)), 1e-3) if poly.any() else 0.1
    img = gui_steps.colormap(s["noise"] / hi)
    img[~poly] = (img[~poly] * 0.25).astype(np.uint8)
    return img


def i_lighting(s, cfg):
    poly = s["mirror"].polygon
    if not poly.any():
        return "No lens found."
    core_t, _ = thresholds(s["noise"], cfg)

    def med(region, x):
        return float(np.median(x[region])) if region.any() else np.nan

    return (f"Background on the lens: {np.percentile(s['bg'][poly], 5):.0f} - {np.percentile(s['bg'][poly], 95):.0f}"
            f" (5th-95th percentile)\n"
            f"Noise (median): inner {med(s['inner'], s['noise']):.3f}, edge band {med(s['edge_band'], s['noise']):.3f}\n"
            f"Dark threshold (median): inner {med(s['inner'], core_t):.2f}, edge band {med(s['edge_band'], core_t):.2f}")


def v_dark(s, cfg):
    img = outline(s["rgb"].copy(), s["valid"], gui_steps.GREEN)
    return outline(img, s["dark"], gui_steps.RED, 2)


def v_dark_threshold(s, cfg):
    poly = s["mirror"].polygon
    core_t, _ = thresholds(s["noise"], cfg)
    img = gui_steps.dim_outside(gui_steps.gray(s["ratio"], 0, 1.4), poly)
    img = tint(img, (s["ratio"] < core_t) & poly, gui_steps.RED, 0.7)
    return outline(img, s["valid"], gui_steps.GREEN)


def i_dark(s, cfg):
    return f"Objects: {measure.label(s['dark'], connectivity=2).max()}"


def i_classify(s, cfg):
    objs = s["analysis"].objects
    size = {"particle": ("eq_diam_um", "max diam"), "fibre": ("length_um", "max length"),
            "large_defect": ("feret_um", "max length")}
    lines = []
    for c in CLASSES:
        o = [x for x in objs if x["class"] == c]
        key, what = size[c]
        lines.append(f"{c:13s} {len(o):3d}   {what} {max((x[key] for x in o), default=0):.0f} um")
    return "\n".join(lines)


def i_metrics(s, cfg):
    return gui_steps.format_metrics(s["metrics"], [
        "lens_found", "analysed_area_mm2", "dirt_coverage_inner_pct", "dirt_coverage_edge_pct", "particle_count",
        "particle_max_diam_um", "fibre_count", "fibre_max_length_um", "large_defect_count", "large_defect_max_um",
        "noise_inner", "noise_edge"])


def step_ui():
    lens = gui_steps.LENS_REGION_UI
    return [
        StepUI("load", "Image", "One LEXT laser-intensity image per device (grey). There is no grid in these images.",
               [P(("um_per_px",), "Pixel size [um/px]", 0.1, 5.0, 0.01,
                  "From the image file (10000 px/cm = 1 um/px). Every um setting below is converted with this.")],
               {"Image": lambda s, c: s["rgb"]}),
        StepUI(
            "lens_region", "Find the lens",
            lens.text + " The apex (magenta) is left out: it shows concentric rings from the measurement.",
            [*lens.params,
             P(("lens", "apex_exclude_um"), "Leave out apex disk [um]", 0, 300, 5,
               "Radius of the disk around the lens centre that is not analysed.")],
            {"Lens areas": v_region, "Image": lambda s, c: s["rgb"]},
            i_region),
        StepUI(
            "lighting", "Even out the lighting",
            "The background is the median over a window wider than any particle (so it follows the stitching "
            "seam's step) and every pixel is divided by it (1.0 = clean lens). The noise map is the local "
            "spread of that ratio: the dark outer zone is grainy, so the dark threshold is lowered there.",
            [P(("illumination", "median_um"), "Median window [um]", 11, 301, 2,
               "Features narrower than this are removed from the background. Must exceed the largest particle."),
             P(("illumination", "blur_um"), "Smoothing [um]", 0, 50, 1),
             P(("dark", "noise_window_um"), "Noise window [um]", 11, 301, 2,
               "Window over which the local noise is measured.")],
            {"Flattened (image / background)": gui_steps.v_ratio, "Background estimate": gui_steps.v_background,
             "Noise map": v_noise, "Image": lambda s, c: s["rgb"]},
            i_lighting),
        StepUI(
            "dark", "Dark objects",
            "A pixel is a dark core when it is below the dark threshold AND further below 1 than k x the "
            "local noise. Cores grow into touching pixels below the grow levels (red = detections).",
            [P(("dark", "t_ratio"), "Dark threshold", 0.2, 0.99, 0.01,
               "Pixel is dark if image / background is below this ..."),
             P(("dark", "k_noise"), "Noise factor k", 0, 15, 0.5,
               "... and below 1 - k x local noise (0 = fixed threshold only)."),
             P(("dark", "t_ratio_low"), "Grown down to", 0.5, 0.995, 0.005,
               "Dark objects grow into touching pixels below this ..."),
             P(("dark", "k_noise_low"), "Grow noise factor", 0, 10, 0.5,
               "... and below 1 - this x local noise."),
             P(("dark", "min_area_px"), "Min. blob size [px]", 1, 100, 1),
             P(("dark", "fill_holes_um2"), "Fill holes up to [um2]", 0, 5000, 50,
               "A defect that shows only its dark outline is filled in, so it isn't taken for a curved fibre.")],
            {"Detections": v_dark, "Below threshold": v_dark_threshold, "Image": lambda s, c: s["rgb"]},
            i_dark),
        StepUI(
            "classify", "Particles, fibres and large defects",
            "Long and thin objects are fibres (or scratches). Of the others, those at least this wide or this "
            "long are large defects, the rest particles.",
            [P(("classify", "fibre_min_elongation"), "Fibre min. elongation", 1, 15, 0.5,
               "Major / minor axis. Fibre if elongation OR thinness is above its limit ..."),
             P(("classify", "fibre_min_thinness"), "Fibre min. thinness", 1, 30, 0.5,
               "Skeleton length^2 / area (about length / width); catches curved fibres."),
             P(("classify", "fibre_min_length_um"), "Fibre min. length [um]", 0, 200, 5,
               "... AND it is at least this long."),
             P(("classify", "large_min_diam_um"), "Large defect min. diameter [um]", 5, 300, 5),
             P(("classify", "large_min_length_um"), "Large defect min. length [um]", 10, 500, 5)],
            {"Classes": gui_steps.v_classes, "Image": lambda s, c: s["rgb"]},
            i_classify),
        StepUI(
            "metrics", "Results",
            "Per-image numbers. Dirt coverage = all objects, as a share of the inner area and of the edge band. "
            "When you're happy, save the parameters and/or run them on all images.",
            [],
            {"Classes": gui_steps.v_classes, "Image": lambda s, c: s["rgb"]},
            i_metrics),
    ]

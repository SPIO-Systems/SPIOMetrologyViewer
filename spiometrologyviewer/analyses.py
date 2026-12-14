"""Analysis types: which pipeline steps, tuning-GUI steps and default tolerances a measurement type uses.

The config key `analysis` picks one; P2 configs without it fall back to `region` ("mirror" / "lens").

    mirror      P2 with mirror: mirror rectangle, dirt, edge chips, offset to the lens
    lens        P2 without mirror: dirt on the lens surface
    p3_mirror   P3 mirror: small particles and large defects on the cream mirror (gold strip ignored)
    grating     P3 grating: particles, streaks and discoloured spots
    alignment   P3 alignment marks: dark-line pattern offset vs the bright-line pattern, and dirt
    lens3d      P4 3D profile: lens shape from LEXT 3D scans (radius of curvature, residual, defects)
    oap3d       P2 3D profile: off-axis parabolic mirror shape from LEXT 3D scans (focal length, angle, residual)
    p1_aperture P1 aperture: size and edges of the opening, dirt on the coating around it
    p1_slit     P1 slit: the same at higher magnification
    p5_mirror   P5 mirror: size of the mirror, dirt and stains on it
    t4_lens     T4 templates: particles, fibres and large defects on the lens (LEXT intensity)
    full_stack  Full stack layer thicknesses: every glass, glue and polymer layer from a LEXT cross-section
    none        no analysis: the images can only be browsed

The 3D profiles (lens3d, oap3d) compare each scan with its master's if measurements.yaml names one
(see master.py).

Each of the P1 / P3 / P4 / P5 modules defines STEPS (pipeline), step_ui() (tuning GUI) and METRICS (tolerances; per analysis
type if a module serves several).
"""
import importlib

MODULES = {"p3_mirror": "p3mirror", "grating": "grating", "alignment": "alignment", "lens3d": "lens3d", "oap3d": "oap3d",
           "p1_aperture": "p1opening", "p1_slit": "p1opening", "p5_mirror": "p5mirror",
           "full_stack": "fullstack", "t4_lens": "t4lens"}
NAMES = ["mirror", "lens", *MODULES, "none"]


def name_of(cfg):
    a = cfg.get("analysis")
    if a:
        if a not in NAMES:
            raise ValueError(f"Unknown analysis {a!r}; one of {', '.join(NAMES)}")
        return a
    return "lens" if cfg.get("region") == "lens" else "mirror"


def _module(name):
    return importlib.import_module(f".{MODULES[name]}", __package__)


def steps(cfg):
    from . import pipeline
    name = name_of(cfg)
    if name == "mirror":
        return pipeline.STEPS
    if name == "lens":
        return pipeline.LENS_STEPS
    if name == "none":
        return []
    return _module(name).STEPS


def step_ui(cfg):
    from . import gui_steps
    name = name_of(cfg)
    if name == "mirror":
        return gui_steps.STEP_UI
    if name == "lens":
        return gui_steps.lens_steps()
    return _module(name).step_ui()


def default_metrics(name):
    if name == "none":
        return []
    metrics = _module(name).METRICS
    return metrics[name] if isinstance(metrics, dict) else metrics

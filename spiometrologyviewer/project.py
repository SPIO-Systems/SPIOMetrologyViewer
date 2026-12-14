"""A project's design, from project.yaml in the project folder (see workspace.py):

    name, description
    measurements   the metrology folder (one subfolder per plate), relative to the project folder
    plates         plate tabs in order; a plate without measurement types gets a Browse tab
    wafer          units per wafer and the device position map
    lens, mirror, oap, aperture, slit, p5_mirror, full_stack   design values, filled into the configs of the analyses that use them (DESIGN)
    legacy         per plate, wafers scanned before the current folder layout (see measurements.py)
    confocal       confocal height / thickness maps (ZaberControl .xlsx files, see confocal.py): their
                   folder, the offset to the device position map, templates and the plates showing them
    spectrometer   where the spectrometer characterizations are and how their IDs name the stack and unit
                   (see performance.py)

A project folder without project.yaml (a workspace from before projects) is read with defaults: the
metrology folder is the project folder, and the plates are those in measurements.yaml.
"""
import copy
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import workspace

FILE = "project.yaml"

# Design value in project.yaml -> {analysis: config path}. These win over the config, and are shown
# locked in the step-by-step tuning. "<analysis>@master" applies to master types only (a type other
# types name as their `master:` in measurements.yaml), over the plain entry: the P4 master was made
# with a smaller R than the replicas, which grow by the polymer's shrinkage while curing.
DESIGN = {
    ("lens", "nominal_roc_um"): {"lens3d": ("nominal_roc_um",)},
    ("lens", "master_roc_um"): {"lens3d@master": ("nominal_roc_um",)},
    ("mirror", "size_um"): {"mirror": ("mirror", "size_um"), "oap3d": ("oap", "mirror_size_um")},
    ("oap", "xof_um"): {"oap3d": ("oap", "xof_um")},
    ("oap", "pf_um"): {"oap3d": ("oap", "pf_um")},
    ("oap", "theta_rad"): {"oap3d": ("oap", "theta_rad")},
    ("aperture", "size_um"): {"p1_aperture": ("opening", "size_um")},
    ("slit", "size_um"): {"p1_slit": ("opening", "size_um")},
    ("p5_mirror", "size_um"): {"p5_mirror": ("mirror", "size_um")},
    ("full_stack", "nominal_um"): {"full_stack": ("nominal_um",)},
}


# Defaults of project.yaml `confocal:` (see confocal.py)
CONFOCAL = {
    "data": None,                 # folder of the ZaberControl .xlsx files, relative to the project folder
    "offset_mm": [0.0, 0.0],      # confocal (x, y) + offset = position map (x, y)
    "template_pattern": r"_T(\d+)_",   # file names matching this are templates (T4: template of P4)
    "template_mirror_x": True,    # templates are measured with flipped polarity: X mirrored
    "plates": ["P1", "P2", "P3", "P4", "P5"],   # plates that get a "Confocal & layers" tab
}


@dataclass
class Project:
    folder: Path
    name: str
    description: str = ""
    metrology: Path = None
    plates: list = field(default_factory=list)
    units: int = None
    positions: Path = None
    design: dict = field(default_factory=dict)   # {"lens": {...}, "mirror": {...}}
    legacy: dict = field(default_factory=dict)   # {plate: {wafer, ...}}
    confocal: dict = field(default_factory=dict)  # project.yaml `confocal:` with defaults (CONFOCAL)
    spectrometer: dict = field(default_factory=dict)   # {"data": Path or None, "id_pattern": regex}

    def is_legacy(self, plate, wafer):
        return wafer in self.legacy.get(plate, ())

    def design_paths(self, analysis, master=False):
        """{config path: value} that project.yaml sets for `analysis` (of a master type: `master`)."""
        found = {}
        for target in [analysis] + ([f"{analysis}@master"] if master else []):
            for (section, key), targets in DESIGN.items():
                value = self.design.get(section, {}).get(key)
                if value is not None and target in targets:
                    found[targets[target]] = value
        return found

    def overlay(self, cfg, analysis, master=False):
        """`cfg` with the project's design values filled in (a copy)."""
        cfg = copy.deepcopy(cfg)
        for path, value in self.design_paths(analysis, master).items():
            d = cfg
            for k in path[:-1]:
                d = d.setdefault(k, {})
            d[path[-1]] = copy.deepcopy(value)
        return cfg


def load(folder=None):
    folder = Path(folder or workspace.PROJECT)
    try:
        data = yaml.safe_load((folder / FILE).read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        data = {}
    w = data.get("wafer") or {}
    return Project(
        folder=folder,
        name=str(data.get("name") or workspace.PROJECT_NAME or folder.name),
        description=str(data.get("description") or ""),
        metrology=workspace.resolve(data.get("measurements") or ".", folder),
        plates=[str(p) for p in data.get("plates") or []],
        units=w.get("units"),
        positions=folder / w.get("positions", "DevicePositionMap.xlsx"),
        design={k: dict(data.get(k) or {}) for k in {s for s, _ in DESIGN}},
        legacy={str(p): {str(n) for n in names or []} for p, names in (data.get("legacy") or {}).items()},
        confocal=_confocal(data.get("confocal") or {}, folder),
        spectrometer=_spectrometer(data.get("spectrometer") or {}, folder),
    )


def _confocal(c, folder):
    c = {**CONFOCAL, **{k: v for k, v in c.items() if v is not None}}
    c["data"] = workspace.resolve(c["data"], folder) if c["data"] else None
    c["offset_mm"] = [float(v) for v in c["offset_mm"]]
    c["plates"] = [str(p) for p in c["plates"] or []]
    return c


SPECTROMETER_ID = r"^(?P<stack>.+_FS\d+)_U(?P<unit>\d+)"   # 17013_2_FS01_U06DG -> 17013_2_FS01, 6


def _spectrometer(section, folder):
    """project.yaml `spectrometer:`: the folder of characterizations (relative to the project folder) and
    the regex with groups `stack` and `unit` that splits a spectrometer ID."""
    data = section.get("data")
    return {"data": workspace.resolve(data, folder) if data else None,
            "id_pattern": str(section.get("id_pattern") or SPECTROMETER_ID)}


def _inline(value, **kw):
    """`value` as YAML on one line (without the "..." end marker PyYAML adds after a lone scalar)."""
    return yaml.safe_dump(value, width=10000, **kw).splitlines()[0]


def save_design(folder, description="", plates=None, units=None, design=None):
    """Write the design values of a new project into its project.yaml (made by workspace.create_project),
    keeping the template's comments where a line is replaced."""
    p = Path(folder) / FILE
    lines = p.read_text(encoding="utf-8").splitlines()

    def put(prefix, value, section=None):
        start = lines.index(f"{section}:") if section else 0   # keys like size_um are in several sections
        for i, line in enumerate(lines):
            if i >= start and line.startswith(prefix):
                comment = line[line.index("#"):] if "#" in line else ""
                lines[i] = f"{prefix} {value}".ljust(33) + comment if comment else f"{prefix} {value}"
                return

    put("description:", _inline(description, default_style='"') if description else '""')
    if plates is not None:
        put("plates:", "[" + ", ".join(plates) + "]")
    if units is not None:
        put("  units:", units)
    for (section, key), _ in DESIGN.items():
        value = (design or {}).get(section, {}).get(key)
        if value is not None and f"{section}:" in lines:
            put(f"  {key}:", _inline(value, default_flow_style=True), section)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")

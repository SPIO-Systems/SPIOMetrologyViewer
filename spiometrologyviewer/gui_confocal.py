"""Confocal height / thickness maps and full stack layer thicknesses (see confocal.py).

ConfocalTab        the top-level "Confocal" tab: one confocal file, or one layer of a full stack, as an
                   interactive 3D surface (fit, tilt, range / TTV) and as a wafer overview per device
PlateConfocalTab   "Confocal & layers" in a plate's tab: per wafer of the plate, its confocal map and
                   the thicknesses of the plate's layers in the full stack the wafer was built into

Templates are measured with flipped polarity (X mirrored relative to the wafers); wherever one is
shown, a red banner says so and the plots are labelled.
"""
import tkinter as tk
from tkinter import ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib import cm, colors as mcolors                                          # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure                                                   # noqa: E402
import numpy as np                                                                     # noqa: E402
import pandas as pd                                                                    # noqa: E402

from . import confocal, inventory, wafer                                               # noqa: E402
from .gui import loading, status                                                       # noqa: E402
from .gui_stats import draw_device_heatmap                                             # noqa: E402

BANNER_BG, BANNER_FG = "#c62828", "white"
CMAPS = ["viridis", "plasma", "coolwarm", "turbo", "cividis"]
SOURCES = ("Confocal file", "Full-stack layer")


class Context:
    """What the confocal tabs share: the project's confocal settings, position map, files, inventory
    and layer results (read once, again on Refresh)."""

    def __init__(self, plates):
        ms = [m for types in plates.values() for m in types]
        proj = next((m.project for m in ms if m.project is not None), None)
        self.cfg = dict(proj.confocal) if proj is not None else dict(confocal_defaults())
        self.offset = tuple(self.cfg.get("offset_mm") or (0.0, 0.0))
        try:
            self.positions = wafer.load_positions(proj.positions) if proj is not None else {}
        except Exception:
            self.positions = {}
        self.layer_m = None   # the Full Stack "Layer thicknesses" measurement type
        for m in ms:
            try:
                if m.load_config().get("analysis") == "full_stack":
                    self.layer_m = m
                    break
            except Exception:
                continue
        self.refresh()

    def refresh(self):
        self._files = self._stacks = self._inv = None
        self._tables = {}

    @property
    def data(self):
        return self.cfg.get("data")

    def files(self):
        if self._files is None:
            with loading(f"Looking for confocal files in {self.data}..."):
                self._files = confocal.find_files(self.data, self.cfg.get("template_pattern"))
        return self._files

    def stacks(self):
        """{full stack: results folder} of the layer thickness results."""
        if self._stacks is None:
            self._stacks = wafer.find_results(self.layer_m.output) if self.layer_m is not None else {}
        return self._stacks

    def layer_table(self, stack):
        """(table, unit) of a full stack, or (None, None) without results."""
        if stack not in self._tables:
            folder = self.stacks().get(stack)
            try:
                with loading(f"Loading the layer thicknesses of {stack}..."):
                    self._tables[stack] = confocal.layer_table(folder) if folder else (None, None)
            except Exception as e:
                status(f"Can't read the layer thicknesses of {stack}: {e}")
                self._tables[stack] = (None, None)
        return self._tables[stack]

    def inventory(self):
        """(wafers, stacks) of the inventory."""
        if self._inv is None:
            try:
                self._inv = inventory.load()
            except Exception:
                self._inv = (None, None)
        return self._inv

    def mirror(self, f):
        """True if file `f` is a template whose X is mirrored."""
        return bool(f.template and self.cfg.get("template_mirror_x", True))

    def load(self, f):
        """The points of confocal file `f` with their devices."""
        with loading(f"Loading {f.path.name}..."):
            df = confocal.load_points(f.path, f.quantity)
        return confocal.assign_devices(df, self.positions, self.offset, self.mirror(f))


def confocal_defaults():
    from .project import CONFOCAL
    return CONFOCAL


def _agg(values, positions):
    """{device: v} -> DataFrame (device index; x, y, v) for draw_device_heatmap."""
    rows = [(d, *positions[d], v) for d, v in values.items() if d in positions and np.isfinite(v)]
    return pd.DataFrame(rows, columns=["device", "x", "y", "v"]).set_index("device")


def _fmt(v, digits=4):
    return "-" if v is None or not np.isfinite(v) else f"{v:.{digits}g}"


def _banner(parent):
    return tk.Label(parent, text="", bg=BANNER_BG, fg=BANNER_FG, font=("Segoe UI", 10, "bold"), padx=8, pady=4,
                    anchor="w", justify="left")


class HeatmapPanel(ttk.Frame):
    """A device heat map (matplotlib), with the hovered device's text under it."""

    def __init__(self, master):
        super().__init__(master)
        self.fig = Figure(dpi=self.winfo_fpixels("1i") * 0.75)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        bar = ttk.Frame(self)
        bar.pack(side="bottom", fill="x")
        NavigationToolbar2Tk(self.canvas, bar, pack_toolbar=False).pack(side="left")
        self.hover = ttk.Label(bar, foreground="#444")
        self.hover.pack(side="left", padx=8)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("motion_notify_event", self._motion)
        self.cells = []

    def show(self, values, positions, label, title, flip=False, fmt_hover=None, empty="No data."):
        self.fig.clear()
        self.cells = []
        ax = self.fig.add_subplot(111)
        agg = _agg(values or {}, positions) if positions else None
        if agg is None or agg.empty:
            ax.set_axis_off()
            ax.text(0.5, 0.5, empty if positions else "No device position map.", ha="center", va="center",
                    transform=ax.transAxes, wrap=True)
        else:
            lo, hi = float(agg["v"].min()), float(agg["v"].max())
            norm = mcolors.Normalize(lo, hi if hi > lo else lo + 1)
            draw_device_heatmap(self.fig, ax, agg, positions, flip, cm.viridis, norm, label,
                                fmt_hover or (lambda d, r: f"device {d}: {_fmt(r['v'], 6)}"), self.cells)
            ax.set_title(title, fontsize=10)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _motion(self, event):
        if event.xdata is None:
            return
        for x0, y0, x1, y1, text in self.cells:
            if x0 <= event.xdata <= x1 and y0 <= event.ydata <= y1:
                self.hover.configure(text=text)
                return
        self.hover.configure(text="")


class ConfocalTab(ttk.Frame):
    """Source bar (a confocal file, or a full stack and layer), then Interactive 3D and Wafer overview."""

    def __init__(self, master, ctx, select_me=None):
        super().__init__(master)
        self.ctx, self.select_me = ctx, select_me
        self.built = False
        self.data = None   # the shown dataset, see _load
        self._labels = {}  # file combobox label -> ConfocalFile
        self.bind("<Map>", lambda e: self.ensure_built())

    def ensure_built(self):
        if self.built:
            return
        self.built = True
        with loading("Loading the confocal tab..."):
            self._build()
            self._fill_sources()

    # ------------------------------------------------------------ layout

    def _build(self):
        self.source = tk.StringVar(value=SOURCES[0])
        self.file_var, self.stack_var, self.layer_var = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.degree = tk.IntVar(value=2)
        self.subtract = tk.BooleanVar(value=False)
        self.show_surface = tk.BooleanVar(value=True)
        self.show_points = tk.BooleanVar(value=True)
        self.unmirror = tk.BooleanVar(value=False)
        self.exag = tk.DoubleVar(value=0.35)
        self.cmap = tk.StringVar(value=CMAPS[0])
        self.flip_y = tk.BooleanVar(value=False)

        bar = ttk.Frame(self, padding=(8, 6))
        bar.pack(side="top", fill="x")
        for s in SOURCES:
            ttk.Radiobutton(bar, text=s, value=s, variable=self.source, command=self._source_changed).pack(side="left")
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=8)
        self.file_box = ttk.Combobox(bar, textvariable=self.file_var, state="readonly", width=70)
        self.file_box.bind("<<ComboboxSelected>>", lambda e: self._load())
        self.stack_lbl = ttk.Label(bar, text="Stack")
        self.stack_box = ttk.Combobox(bar, textvariable=self.stack_var, state="readonly", width=22)
        self.stack_box.bind("<<ComboboxSelected>>", lambda e: self._stack_chosen())
        self.layer_lbl = ttk.Label(bar, text="Layer")
        self.layer_box = ttk.Combobox(bar, textvariable=self.layer_var, state="readonly", width=24)
        self.layer_box.bind("<<ComboboxSelected>>", lambda e: self._load())
        ttk.Button(bar, text="Refresh", command=self._refresh).pack(side="right")
        self.where = ttk.Label(self, foreground="#666", padding=(8, 0))
        self.where.pack(side="top", fill="x")

        self.banner = _banner(self)

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)
        view = ttk.Frame(self.nb)
        self.nb.add(view, text="  Interactive 3D  ")
        over = ttk.Frame(self.nb)
        self.nb.add(over, text="  Wafer overview  ")

        # 3D: controls and numbers on the left, the plot on the right
        pw = int(300 * self.winfo_fpixels("1i") / 96)
        left = ttk.Frame(view, padding=8, width=pw)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        ttk.Separator(view, orient="vertical").pack(side="left", fill="y")
        box = ttk.LabelFrame(left, text="Surface", padding=6)
        box.pack(fill="x")
        row = ttk.Frame(box)
        row.pack(fill="x")
        ttk.Label(row, text="Fit degree").pack(side="left")
        ttk.Spinbox(row, from_=1, to=confocal.MAX_DEGREE, textvariable=self.degree, width=4,
                    command=self.redraw).pack(side="left", padx=6)
        ttk.Checkbutton(box, text="Subtract 1st-degree plane", variable=self.subtract,
                        command=self.redraw).pack(anchor="w")
        ttk.Checkbutton(box, text="Fitted surface", variable=self.show_surface, command=self.redraw).pack(anchor="w")
        ttk.Checkbutton(box, text="Measured points", variable=self.show_points, command=self.redraw).pack(anchor="w")
        self.unmirror_chk = ttk.Checkbutton(box, text="Template: un-mirror X (wafer orientation)",
                                            variable=self.unmirror, command=self._load)
        self.unmirror_chk.pack(anchor="w")
        ttk.Label(box, text="Height exaggeration").pack(anchor="w", pady=(6, 0))
        ttk.Scale(box, from_=0.05, to=1.5, variable=self.exag, orient="horizontal",
                  command=lambda v: self._exag_changed()).pack(fill="x")
        row = ttk.Frame(box)
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="Colours").pack(side="left")
        cb = ttk.Combobox(row, textvariable=self.cmap, values=CMAPS, state="readonly", width=12)
        cb.pack(side="left", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        res = ttk.LabelFrame(left, text="Results", padding=6)
        res.pack(fill="both", expand=True, pady=(8, 0))
        self.numbers = ttk.Label(res, font=("Consolas", 9), justify="left", anchor="nw")
        self.numbers.pack(fill="both", expand=True)

        plot = ttk.Frame(view)
        plot.pack(side="left", fill="both", expand=True)
        self.fig = Figure(dpi=self.winfo_fpixels("1i") * 0.75)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot)
        tb = ttk.Frame(plot)
        tb.pack(side="bottom", fill="x")
        NavigationToolbar2Tk(self.canvas, tb, pack_toolbar=False).pack(side="left")
        ttk.Label(tb, text="Drag: rotate, right-drag: zoom", foreground="#666").pack(side="left", padx=8)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.ax3d = None

        obar = ttk.Frame(over, padding=(8, 4))
        obar.pack(side="top", fill="x")
        ttk.Checkbutton(obar, text="Flip Y", variable=self.flip_y, command=self.redraw_overview).pack(side="left")
        self.over_note = ttk.Label(obar, foreground="#666")
        self.over_note.pack(side="left", padx=12)
        self.heat = HeatmapPanel(over)
        self.heat.pack(fill="both", expand=True)

    def _source_changed(self):
        for w in (self.file_box, self.stack_lbl, self.stack_box, self.layer_lbl, self.layer_box):
            w.pack_forget()
        if self.source.get() == SOURCES[0]:
            self.file_box.pack(side="left")
        else:
            for w in (self.stack_lbl, self.stack_box, self.layer_lbl, self.layer_box):
                w.pack(side="left", padx=(0, 4))
        self._load()

    def _fill_sources(self):
        files = self.ctx.files()
        wafers = [f for f in files if not f.template]
        templates = [f for f in files if f.template]
        self._labels = {f.label: f for f in wafers + templates}
        self.file_box.configure(values=list(self._labels))
        if self.file_var.get() not in self._labels:
            self.file_var.set(next(iter(self._labels), ""))
        stacks = list(self.ctx.stacks())
        self.stack_box.configure(values=stacks)
        if self.stack_var.get() not in stacks:
            self.stack_var.set(stacks[0] if stacks else "")
        self._fill_layers()
        if not self.ctx.data:
            self.where.configure(text="No confocal folder: set `confocal: data:` in project.yaml.")
        else:
            self.where.configure(text=f"{len(wafers)} wafer and {len(templates)} template file(s) in {self.ctx.data}")
        if not files and stacks:
            self.source.set(SOURCES[1])
        self._source_changed()

    def _fill_layers(self):
        table, _ = self.ctx.layer_table(self.stack_var.get()) if self.stack_var.get() else (None, None)
        layers = list(table.columns) if table is not None else []
        self.layer_box.configure(values=layers)
        if self.layer_var.get() not in layers:
            self.layer_var.set(layers[0] if layers else "")

    def _stack_chosen(self):
        self._fill_layers()
        self._load()

    def _refresh(self):
        self.ctx.refresh()
        self._fill_sources()

    def show_file(self, path):
        """Show confocal file `path` (from a plate's Confocal & layers tab)."""
        if self.select_me:
            self.select_me()
        self.ensure_built()
        f = next((f for f in self._labels.values() if f.path == path), None)
        if f is None:
            return
        self.source.set(SOURCES[0])
        self.file_var.set(f.label)
        self._source_changed()
        self.nb.select(0)

    # ------------------------------------------------------------ data

    def _load(self):
        """Read the chosen source into self.data: x, y, z (plotted coordinates and values), values
        {device: v}, label, unit, thickness (TTV), template, mirrored (X shown as measured), title."""
        self.data = None
        try:
            if self.source.get() == SOURCES[0]:
                f = self._labels.get(self.file_var.get())
                if f is not None:
                    df = self.ctx.load(f)
                    mirrored = self.ctx.mirror(f)
                    if mirrored and self.unmirror.get():   # back to wafer orientation, confocal frame
                        x, y = df["xd"] - self.ctx.offset[0], df["yd"] - self.ctx.offset[1]
                    else:
                        x, y = df["x"], df["y"]
                    q = f.quantity.capitalize()
                    self.data = dict(x=x.to_numpy(), y=y.to_numpy(), z=df["value"].to_numpy(),
                                     values=confocal.device_values(df), label=f"{q} [um]", unit="um",
                                     thickness=f.quantity == "thickness", template=f.template,
                                     mirrored=mirrored and not self.unmirror.get(), file_mirrored=mirrored,
                                     title=f"{f.name}  {f.time:%Y-%m-%d %H:%M}" if f.time else f.name,
                                     unassigned=int(df["device"].isna().sum()))
            else:
                stack, layer = self.stack_var.get(), self.layer_var.get()
                table, unit = self.ctx.layer_table(stack) if stack else (None, None)
                if table is not None and layer in table:
                    v = table[layer].dropna()
                    v = v[[d in self.ctx.positions for d in v.index]]
                    pos = self.ctx.positions
                    self.data = dict(x=np.array([pos[d][0] for d in v.index], dtype=float),
                                     y=np.array([pos[d][1] for d in v.index], dtype=float), z=v.to_numpy(float),
                                     values={int(d): float(x) for d, x in v.items()}, label=f"{layer} [{unit}]",
                                     unit=unit, thickness=True, template=False, mirrored=False,
                                     file_mirrored=False, title=f"{stack}: {layer}", unassigned=0)
        except Exception as e:
            status(f"Can't load: {e}")
        self._update_banner()
        self.redraw()
        self.redraw_overview()

    def _update_banner(self):
        d = self.data
        state = "normal" if d and d["file_mirrored"] else "disabled"
        self.unmirror_chk.configure(state=state)
        if not d or not d["file_mirrored"]:
            self.banner.pack_forget()
            return
        how = ("3D: shown un-mirrored (wafer orientation)." if not d["mirrored"]
               else "3D: shown AS MEASURED (X mirrored).")
        self.banner.configure(text=f"⚠  {confocal.MIRROR_NOTE}.  {how}  "
                                   f"Wafer overview: mirrored back onto the wafer's device positions.")
        self.banner.pack(side="top", fill="x", before=self.nb)

    # ------------------------------------------------------------ drawing

    def _exag_changed(self):
        if self.ax3d is not None and self.data is not None:
            self._set_aspect(self.ax3d)
            self.canvas.draw_idle()

    def _set_aspect(self, ax):
        d = self.data
        dx = float(np.ptp(d["x"])) or 1.0
        dy = float(np.ptp(d["y"])) or 1.0
        ax.set_box_aspect((dx, dy, max(dx, dy) * float(self.exag.get())))

    def redraw(self):
        if not self.built:
            return
        self.fig.clear()
        self.ax3d = None
        d = self.data
        if d is None or np.isfinite(d["z"]).sum() < 3:
            ax = self.fig.add_subplot(111)
            ax.set_axis_off()
            ax.text(0.5, 0.5, "Nothing to show: pick a confocal file or a full stack and layer.",
                    ha="center", va="center", transform=ax.transAxes)
            self.numbers.configure(text="")
            self.canvas.draw_idle()
            return
        try:
            degree = int(self.degree.get())
        except (tk.TclError, ValueError):
            degree = 2
        try:
            a = confocal.analyse(d["x"], d["y"], d["z"], degree, self.subtract.get())
        except ValueError as e:
            self.numbers.configure(text=str(e))
            self.canvas.draw_idle()
            return
        x, y, z = d["x"], d["y"], d["z"]
        sub = a.plane if self.subtract.get() else None
        zp = z - sub.evaluate(x, y) if sub is not None else z
        gx, gy, gz = confocal.surface_grid(x, y, z, a.fit, 60, subtract=sub)
        both = np.concatenate([gz[np.isfinite(gz)], zp[np.isfinite(zp)]])
        lo, hi = (float(both.min()), float(both.max())) if both.size else (0.0, 1.0)
        norm = mcolors.Normalize(lo, hi if hi > lo else lo + 1)
        cmap = matplotlib.colormaps[self.cmap.get()]

        ax = self.fig.add_subplot(111, projection="3d")
        self.ax3d = ax
        if self.show_surface.get():
            ax.plot_surface(gx, gy, gz, cmap=cmap, norm=norm, linewidth=0, antialiased=False, alpha=0.85)
        if self.show_points.get():
            ax.scatter(x, y, zp, c=zp, cmap=cmap, norm=norm, edgecolors="k", s=22, depthshade=False)
        self._set_aspect(ax)
        zl = d["label"] + (" - plane" if sub is not None else "")
        ax.set_xlabel("X (mm)" + ("  [MIRRORED]" if d["mirrored"] else ""), color=BANNER_BG if d["mirrored"] else "black")
        ax.set_ylabel("Y (mm)")
        ax.set_zlabel(zl)
        title = d["title"] + ("   [TEMPLATE: X mirrored]" if d["mirrored"] else
                              "   [template, un-mirrored]" if d["file_mirrored"] else "")
        ax.set_title(title, fontsize=10, color=BANNER_BG if d["mirrored"] else "black")
        self.fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label=zl, shrink=0.6, pad=0.1)
        self.canvas.draw_idle()
        self._numbers(a, d)

    def _numbers(self, a, d):
        u = d["unit"]
        lines = [f"Points        {a.n}", f"Fit degree    {a.fit.degree}", f"RMS residual  {_fmt(a.fit.rms)} {u}", "",
                 f"Slope X       {_fmt(a.p)} {u}/mm", f"Slope Y       {_fmt(a.q)} {u}/mm"]
        if u == "um":
            lines += [f"A (about X)   {a.a_deg:.5f} deg", f"              {np.radians(a.a_deg) * 1e6:.1f} urad",
                      f"B (about Y)   {a.b_deg:.5f} deg", f"              {np.radians(a.b_deg) * 1e6:.1f} urad"]
        else:
            lines += ["A, B          n/a (values in px:", "              calibrate um_per_px)"]
        name = "TTV" if d["thickness"] else "Range"
        if self.subtract.get():
            name += " (plane removed)"
        lines += ["", f"Min           {_fmt(a.zmin, 6)} {u}", f"Max           {_fmt(a.zmax, 6)} {u}",
                  f"{name:<13} {_fmt(a.range)} {u}"]
        if d["mirrored"]:
            lines += ["", "X MIRRORED (template):", "B has the opposite sign", "to the wafer orientation."]
        if d["unassigned"]:
            lines += ["", f"{d['unassigned']} point(s) not on a device", "(check confocal offset_mm)"]
        self.numbers.configure(text="\n".join(lines))

    def redraw_overview(self):
        if not self.built:
            return
        d = self.data
        if d is None:
            self.heat.show({}, self.ctx.positions, "", "", empty="Nothing to show.")
            self.over_note.configure(text="")
            return
        title = d["title"] + ("   [template: X mirrored back to the wafer's devices]" if d["file_mirrored"] else "")
        self.heat.show(d["values"], self.ctx.positions, d["label"], title, self.flip_y.get(),
                       lambda dev, r: f"device {dev}: {_fmt(r['v'], 6)} {d['unit']}")
        lo, hi, rng = confocal.stats(list(d["values"].values()))
        self.over_note.configure(text=f"{len(d['values'])} devices   min {_fmt(lo)}   max {_fmt(hi)}   "
                                      f"{'TTV' if d['thickness'] else 'range'} {_fmt(rng)} {d['unit']}")


class PlateConfocalTab(ttk.Frame):
    """Per wafer of `plate`: its confocal map (newest file first) and the plate's layers in the full
    stack it was built into, both per device. Templates are only in the Confocal tab."""

    def __init__(self, master, plate, ctx, open_in_3d=None):
        super().__init__(master)
        self.plate, self.ctx, self.open_in_3d = plate, ctx, open_in_3d
        self.built = False
        self._files = {}
        self.bind("<Map>", lambda e: self.ensure_built())

    def ensure_built(self):
        if self.built:
            return
        self.built = True
        with loading(f"Loading the confocal & layers tab of {self.plate}..."):
            self._build()
            self._fill_wafers()

    def _build(self):
        self.wafer_var, self.file_var, self.layer_var = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.flip_y = tk.BooleanVar(value=False)
        bar = ttk.Frame(self, padding=(8, 6))
        bar.pack(side="top", fill="x")
        ttk.Label(bar, text="Wafer").pack(side="left")
        self.wafer_box = ttk.Combobox(bar, textvariable=self.wafer_var, state="readonly", width=28)
        self.wafer_box.pack(side="left", padx=6)
        self.wafer_box.bind("<<ComboboxSelected>>", lambda e: self._wafer_chosen())
        ttk.Checkbutton(bar, text="Flip Y", variable=self.flip_y, command=self._redraw).pack(side="left", padx=8)
        ttk.Button(bar, text="Refresh", command=self._refresh).pack(side="right")

        panes = ttk.PanedWindow(self, orient="horizontal")
        panes.pack(fill="both", expand=True)
        left, right = ttk.Frame(panes), ttk.Frame(panes)
        panes.add(left, weight=1)
        panes.add(right, weight=1)

        head = ttk.Frame(left, padding=(8, 2))
        head.pack(side="top", fill="x")
        ttk.Label(head, text="Confocal", font=("Segoe UI", 10, "bold")).pack(side="left")
        self.file_box = ttk.Combobox(head, textvariable=self.file_var, state="readonly", width=46)
        self.file_box.pack(side="left", padx=6)
        self.file_box.bind("<<ComboboxSelected>>", lambda e: self._draw_confocal())
        self.open_btn = ttk.Button(head, text="Open in 3D", command=self._open)
        self.open_btn.pack(side="left")
        self.conf_note = ttk.Label(left, foreground="#666", padding=(8, 0))
        self.conf_note.pack(side="top", fill="x")
        self.conf_map = HeatmapPanel(left)
        self.conf_map.pack(fill="both", expand=True)

        head = ttk.Frame(right, padding=(8, 2))
        head.pack(side="top", fill="x")
        ttk.Label(head, text="Layer thickness", font=("Segoe UI", 10, "bold")).pack(side="left")
        self.layer_box = ttk.Combobox(head, textvariable=self.layer_var, state="readonly", width=24)
        self.layer_box.pack(side="left", padx=6)
        self.layer_box.bind("<<ComboboxSelected>>", lambda e: self._draw_layer())
        self.layer_note = ttk.Label(right, foreground="#666", padding=(8, 0))
        self.layer_note.pack(side="top", fill="x")
        self.layer_map = HeatmapPanel(right)
        self.layer_map.pack(fill="both", expand=True)

    def _refresh(self):
        self.ctx.refresh()
        self._fill_wafers()

    def _fill_wafers(self):
        wafers_df, stacks_df = self.ctx.inventory()
        files = self.ctx.files()
        names = confocal.plate_wafers(self.plate, files, wafers_df, stacks_df)
        measured = [n for n in names if any(not f.template and confocal.same_wafer(f.name, n) for f in files)]
        self.wafer_box.configure(values=names)
        if self.wafer_var.get() not in names:
            self.wafer_var.set(measured[0] if measured else names[0] if names else "")
        self._wafer_chosen()

    def _wafer_chosen(self):
        w = self.wafer_var.get()
        files = [f for f in self.ctx.files() if not f.template and confocal.same_wafer(f.name, w)]
        self._files = {f.label: f for f in files}
        self.file_box.configure(values=list(self._files))
        self.file_var.set(next(iter(self._files), ""))
        # the full stack this wafer is in, and the plate's layers in it
        _, stacks_df = self.ctx.inventory()
        self.full_stack, self.first_stack = confocal.stack_of_wafer(w, stacks_df) if w else (None, None)
        table, unit = self.ctx.layer_table(self.full_stack) if self.full_stack else (None, None)
        layers = confocal.layers_of_plate(self.plate, list(table.columns)) if table is not None else []
        self.layer_box.configure(values=layers)
        if self.layer_var.get() not in layers:
            self.layer_var.set(layers[0] if layers else "")
        self._redraw()

    def _redraw(self):
        self._draw_confocal()
        self._draw_layer()

    def _draw_confocal(self):
        f = self._files.get(self.file_var.get())
        self.open_btn.configure(state="normal" if f else "disabled")
        if f is None:
            self.conf_note.configure(text="")
            self.conf_map.show({}, self.ctx.positions, "", "", empty=(
                f"No confocal measurement of {self.wafer_var.get() or 'this wafer'}"
                + ("" if self.ctx.data else "\n(no confocal folder: set `confocal: data:` in project.yaml)")))
            return
        try:
            df = self.ctx.load(f)
        except Exception as e:
            self.conf_note.configure(text=f"Can't read {f.path.name}: {e}")
            self.conf_map.show({}, self.ctx.positions, "", "", empty="Can't read the file.")
            return
        values = confocal.device_values(df)
        lo, hi, rng = confocal.stats(df["value"])
        note = (f"{len(values)} devices   {'TTV' if f.quantity == 'thickness' else 'range'} {_fmt(rng)} um"
                f"   ({len(self._files)} measurement(s) of this wafer)")
        self.conf_note.configure(text=note)
        q = f.quantity.capitalize()
        self.conf_map.show(values, self.ctx.positions, f"{q} [um]", f"{f.name}: {q.lower()}", self.flip_y.get(),
                           lambda dev, r: f"device {dev}: {q.lower()} {_fmt(r['v'], 6)} um")

    def _draw_layer(self):
        w, layer = self.wafer_var.get(), self.layer_var.get()
        if not self.full_stack:
            self.layer_note.configure(text="")
            self.layer_map.show({}, self.ctx.positions, "", "",
                                empty=f"{w or 'This wafer'} is not in a full stack yet (inventory/stacks.csv).")
            return
        table, unit = self.ctx.layer_table(self.full_stack)
        if table is None:
            self.layer_note.configure(text=f"In {self.full_stack} (via {self.first_stack})")
            self.layer_map.show({}, self.ctx.positions, "", "",
                                empty=f"No layer thickness results for {self.full_stack} yet.")
            return
        values = {int(d): float(v) for d, v in table[layer].dropna().items()} if layer in table else {}
        self.layer_note.configure(text=f"From {self.full_stack} (via {self.first_stack}), in {unit}"
                                       + ("   - not calibrated: set um_per_px" if unit == "px" else ""))
        self.layer_map.show(values, self.ctx.positions, f"{layer} [{unit}]", f"{self.full_stack}: {layer}",
                            self.flip_y.get(), lambda dev, r: f"device {dev}: {layer} {_fmt(r['v'], 6)} {unit}")

    def _open(self):
        f = self._files.get(self.file_var.get())
        if f is not None and self.open_in_3d:
            self.open_in_3d(f.path)

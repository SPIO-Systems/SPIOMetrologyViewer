"""Performance tab: the optical specs of the finished spectrometers (SPIO Spectrometer App) against every
metrology parameter of the plates they are made of (see performance.py).

Views: the sensitivity matrix (Spearman rank correlation of each parameter with each spec), the
ranking of the parameters for one spec, and one parameter against one spec per unit. Clicking a
matrix cell or a ranking bar opens that pair. With a handful of units a correlation only says where
to look: n is always shown."""
import os
import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib import cm, colors as mcolors                                      # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure                                               # noqa: E402
from matplotlib.patches import Rectangle                                           # noqa: E402
import numpy as np                                                                 # noqa: E402
import pandas as pd                                                                # noqa: E402

from . import inventory, performance, style                                               # noqa: E402
from .gui import ScrollFrame, draw, loading, status                                      # noqa: E402
from .gui_stats import tol_lines                                                   # noqa: E402
from .gui_wafer import COLORS, fmt                                                 # noqa: E402

VIEWS = ["Sensitivity matrix", "Ranking for one spec", "Parameter vs spec"]
FAIL_BG = "#fadbd8"
NAN_COLOR = "#e0e0e0"


def short_id(uid, stack, unit):
    """17013_2_FS01_U06DG -> FS01-U06 (the ID itself if it doesn't name a stack and unit)."""
    m = re.search(r"(FS\d+)$", str(stack or ""))
    return f"{m.group(1)}-U{int(unit):02d}" if m and pd.notna(unit) else str(uid)


class PerformanceTab(ttk.Frame):
    """Loads the first time it is shown, and again with Reload (after new characterizations, results or
    stacks in the inventory)."""

    def __init__(self, master, plates=None):
        super().__init__(master)
        self.plates = plates
        self.data = None
        self.rho = self.n = None
        self.pw = int(320 * style.factor())
        self.view = tk.StringVar(value=VIEWS[0])
        self.spec_var = tk.StringVar()
        self.param_var = tk.StringVar()
        self.tol_only = tk.BooleanVar(value=False)
        self.mode = tk.StringVar(value=performance.NEWEST)   # which analysis of each unit
        self.min_n = tk.IntVar(value=4)   # with 3 units rho can only be +-1 or +-0.5
        self.top_n = tk.IntVar(value=30)
        self.plate_checks = {}   # plate -> BooleanVar
        self.unit_checks = {}    # spectrometer_id -> BooleanVar
        self.colors = {}         # stack -> colour
        self._cells = None       # matrix: (rows, columns) drawn, for clicks and hover
        self._bars = None        # ranking: parameter columns drawn
        self._points = {}        # scatter artist -> rows
        self._dirty = True
        self._stacks_mtime = None
        self._build()
        self.bind("<Map>", lambda e: self._on_show())

    def mark_stale(self):
        """Reload the next time the tab is shown (new results)."""
        self._dirty = True

    @staticmethod
    def _stacks_changed_at():
        """When the stacks or spectrometers (delivered analyses, focus distances) were last changed."""
        times = []
        for f in (inventory.STACKS_CSV, inventory.SPECTROMETERS_CSV):
            try:
                times.append(f.stat().st_mtime)
            except OSError:
                times.append(None)
        return tuple(times)

    def _on_show(self):
        """Load the first time, and again after a batch run or a change of the stacks (Inventory tab)."""
        with loading("Performance: checking whether the stacks or spectrometers changed..."):
            changed = self._dirty or self._stacks_changed_at() != self._stacks_mtime
        if changed:
            self.reload()

    # ------------------------------------------------------------ layout

    def _build(self):
        left = ttk.Frame(self, padding=8, width=self.pw)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        ttk.Separator(self, orient="vertical").pack(side="left", fill="y")

        top = ttk.Frame(left)
        top.pack(fill="x")
        ttk.Button(top, text="Reload", command=self.reload).pack(side="left")
        self.source = ttk.Label(left, foreground="#555", wraplength=self.pw - 20, justify="left",
                                font=style.font(8))
        self.source.pack(fill="x", pady=(4, 0))

        view = ttk.LabelFrame(left, text="View", padding=6)
        view.pack(fill="x", pady=(8, 0))
        for v in VIEWS:
            ttk.Radiobutton(view, text=v, value=v, variable=self.view, command=self.redraw).pack(anchor="w")

        sel = ttk.LabelFrame(left, text="Spec and parameter", padding=6)
        sel.pack(fill="x", pady=(8, 0))
        ttk.Label(sel, text="Spectrometer spec").pack(anchor="w")
        self.spec_box = ttk.Combobox(sel, textvariable=self.spec_var, state="readonly")
        self.spec_box.pack(fill="x")
        self.spec_box.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        ttk.Label(sel, text="Metrology parameter (Parameter vs spec)").pack(anchor="w", pady=(6, 0))
        self.param_box = ttk.Combobox(sel, textvariable=self.param_var, state="readonly")
        self.param_box.pack(fill="x")
        self.param_box.bind("<<ComboboxSelected>>", lambda e: self._show_pair(self.param_var.get()))

        opts = ttk.LabelFrame(left, text="Parameters", padding=6)
        opts.pack(fill="x", pady=(8, 0))
        self.plate_frame = ttk.Frame(opts)
        self.plate_frame.pack(fill="x")
        ttk.Checkbutton(opts, text="Only those with tolerances", variable=self.tol_only,
                        command=self.redraw).pack(anchor="w", pady=(4, 0))
        row = ttk.Frame(opts)
        row.pack(fill="x", pady=(4, 0))
        ttk.Label(row, text="Min. units").pack(side="left")
        ttk.Spinbox(row, from_=2, to=99, width=4, textvariable=self.min_n,
                    command=self._recompute).pack(side="left", padx=(4, 12))
        ttk.Label(row, text="Rows").pack(side="left")
        ttk.Spinbox(row, from_=5, to=200, increment=5, width=5, textvariable=self.top_n,
                    command=self.redraw).pack(side="left", padx=4)

        units = ttk.LabelFrame(left, text="Units", padding=6)
        units.pack(fill="both", expand=True, pady=(8, 0))
        row = ttk.Frame(units)
        row.pack(fill="x", pady=(0, 4))
        ttk.Label(row, text="Analysis:").pack(side="left")
        mode = ttk.Combobox(row, textvariable=self.mode, values=performance.MODES, state="readonly", width=10)
        mode.pack(side="left", padx=4)
        mode.bind("<<ComboboxSelected>>", lambda e: self.reload())
        ttk.Label(row, text="(delivered: Inventory)", foreground="#777", font=style.font(8)).pack(side="left")
        self.notes = ttk.Label(units, foreground="#c62828", wraplength=self.pw - 40, justify="left",
                               font=style.font(8))
        self.notes.pack(side="bottom", fill="x", pady=(4, 0))
        btns = ttk.Frame(units)
        btns.pack(fill="x")
        for text, fn in (("All", lambda: self._set_units(True)), ("None", lambda: self._set_units(False)),
                         ("Linked", self._linked_only)):
            ttk.Button(btns, text=text, width=7, command=fn).pack(side="left", padx=(0, 4))
        self.unit_list = ScrollFrame(units)
        self.unit_list.pack(fill="both", expand=True, pady=(4, 0))

        right = ttk.PanedWindow(self, orient="vertical")
        right.pack(side="left", fill="both", expand=True)
        plot = ttk.Frame(right)
        right.add(plot, weight=3)
        self.fig = Figure(dpi=style.fig_dpi())
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot)
        bar = ttk.Frame(plot)
        bar.pack(side="bottom", fill="x")
        NavigationToolbar2Tk(self.canvas, bar, pack_toolbar=False).pack(side="left")
        self.status = ttk.Label(bar, foreground="#444")
        self.status.pack(side="left", padx=8)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("pick_event", self._on_pick)

        table = ttk.Frame(right, padding=(6, 4))
        right.add(table, weight=1)
        head = ttk.Frame(table)
        head.pack(fill="x")
        self.table_lbl = ttk.Label(head, font=style.font(9, "bold"), text="Units")
        self.table_lbl.pack(side="left")
        ttk.Button(head, text="Export joined table CSV...", command=self._export).pack(side="right")
        self.tree = ttk.Treeview(table, show="headings", height=6)
        self.tree.tag_configure("fail", background=FAIL_BG)
        sb = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        sx = ttk.Scrollbar(table, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=sb.set, xscrollcommand=sx.set)
        sx.pack(side="bottom", fill="x")
        self.tree.pack(side="left", fill="both", expand=True, pady=(4, 0))
        sb.pack(side="right", fill="y", pady=(4, 0))

    # ------------------------------------------------------------ data

    def reload(self):
        self._dirty = False
        self._stacks_mtime = self._stacks_changed_at()
        try:
            with loading("Performance: reading the spectrometer results and the metrology..."):
                self.data = performance.load(plates=self.plates, progress=lambda t: status(f"Performance: {t}"),
                                             mode=self.mode.get())
        except FileNotFoundError as e:
            self.data = None
            self.source.configure(text=str(e))
        except Exception as e:
            self.data = None
            messagebox.showerror("Performance", f"Could not load the data:\n{e}", parent=self)
        with loading("Performance: listing the units and specs..."):
            self._fill_lists()
        self._recompute()

    def _fill_lists(self):
        d = self.data
        for w in self.plate_frame.winfo_children():
            w.destroy()
        self.unit_list.clear()
        if d is None:
            self.notes.configure(text="")
            self.spec_box.configure(values=[])
            self.param_box.configure(values=[])
            return
        t = d.table
        used = t["analysis_used"].str.split(":").str[0].value_counts()
        how = ", ".join(f"{n} {k}" for k, n in used.items())
        self.source.configure(text=f"{len(t)} unit(s), {len(d.specs)} spec(s), {len(d.params)} metrology "
                                   f"parameter(s). {self.mode.get()} analysis of each unit: {how}.")
        self.notes.configure(text="\n".join(d.notes))
        self.specs = {s.title: s for s in d.specs.values() if s.column in d.spec_columns()}
        self.spec_box.configure(values=list(self.specs))
        if self.spec_var.get() not in self.specs and self.specs:
            self.spec_var.set(next(iter(self.specs)))

        old = {p: v.get() for p, v in self.plate_checks.items()}
        self.plate_checks = {}
        for i, plate in enumerate(dict.fromkeys(p.plate for p in d.params.values())):
            var = tk.BooleanVar(value=old.get(plate, True))
            self.plate_checks[plate] = var
            ttk.Checkbutton(self.plate_frame, text=plate, variable=var, command=self.redraw).grid(
                row=i // 3, column=i % 3, sticky="w", padx=(0, 8))

        palette = [mcolors.to_hex(c) for c in cm.tab10.colors]
        self.colors = {s: palette[i % len(palette)] for i, s in enumerate(t["stack"].fillna("?").unique())}
        old = {u: v.get() for u, v in self.unit_checks.items()}
        self.unit_checks = {}
        for _, r in t.iterrows():
            uid = r["spectrometer_id"]
            var = tk.BooleanVar(value=old.get(uid, True))
            self.unit_checks[uid] = var
            row = ttk.Frame(self.unit_list.inner)
            row.pack(fill="x", pady=1)
            tk.Label(row, background=self.colors[r["stack"] if pd.notna(r["stack"]) else "?"],
                     width=2).pack(side="left", padx=(0, 4))
            ttk.Checkbutton(row, text=uid, variable=var, command=self._recompute).pack(side="left")
            info = [] if r["linked"] else ["no plates"]
            info += [f"inventory: {r['inventory']}"] if r["inventory"] else []
            info += [f"{int(r[performance.FAILED])} check(s) failed"] if r[performance.FAILED] else []
            if info:
                ttk.Label(self.unit_list.inner, text=", ".join(info), foreground="#777",
                          font=style.font(8)).pack(anchor="w", padx=(36, 0))

    def _set_units(self, on):
        for v in self.unit_checks.values():
            v.set(on)
        self._recompute()

    def _linked_only(self):
        linked = dict(zip(self.data.table["spectrometer_id"], self.data.table["linked"])) if self.data else {}
        for uid, v in self.unit_checks.items():
            v.set(bool(linked.get(uid)))
        self._recompute()

    def units(self):
        return [u for u, v in self.unit_checks.items() if v.get()]

    def _recompute(self):
        """Correlations over the ticked units (after a change of units or of the minimum number)."""
        if self.data is None or not self.data.params:
            self.rho = self.n = None
        else:
            try:
                min_n = max(2, int(self.min_n.get()))
            except (tk.TclError, ValueError):
                min_n = 4
            with loading(f"Performance: correlating {len(self.data.params)} parameters with "
                         f"{len(self.data.spec_columns())} specs over {len(self.units())} units..."):
                self.rho, self.n = self.data.correlations(min_n=min_n, units=self.units())
        self.redraw()

    def spec(self):
        return self.specs.get(self.spec_var.get()) if self.data is not None else None

    def shown_params(self):
        """Parameter columns passing the plate and tolerance filters."""
        if self.data is None:
            return []
        plates = {p for p, v in self.plate_checks.items() if v.get()}
        return [c for c, p in self.data.params.items()
                if p.plate in plates and (p.metric is not None or not self.tol_only.get())]

    def ranked(self, spec):
        """Shown parameters with a correlation for `spec`, strongest first (equal ones: most units first)."""
        if self.rho is None or spec is None:
            return pd.Series(dtype=float)
        r = self.rho.loc[self.shown_params(), spec.column].dropna()
        order = pd.DataFrame({"abs": r.abs().round(6), "n": self.n.loc[r.index, spec.column]})
        return r.reindex(order.sort_values(["abs", "n"], ascending=False, kind="stable").index)

    # ------------------------------------------------------------ drawing

    def redraw(self):
        if not self.winfo_exists():
            return
        with loading(f"Performance: {self.view.get().lower()}..."):
            self._redraw()

    def _redraw(self):
        self.fig.clear()
        self._cells = self._bars = None
        self._points = {}
        self.status.configure(text="")
        spec = self.spec()
        params = self.shown_params()
        self.param_box.configure(values=params)
        if params and self.param_var.get() not in params:
            r = self.ranked(spec)
            self.param_var.set(r.index[0] if len(r) else params[0])
        ax = self.fig.add_subplot(111)
        if self.data is None or spec is None or not params:
            ax.set_axis_off()
            text = self.source.cget("text") if self.data is None else \
                "No spectrometer results." if spec is None else "No metrology parameters to show."
            ax.text(0.5, 0.5, text or "Nothing loaded.", ha="center", va="center", color="#888",
                    transform=ax.transAxes, wrap=True)
        else:
            view = self.view.get()
            if view == VIEWS[0]:
                self._matrix(ax, spec)
            elif view == VIEWS[1]:
                self._ranking(ax, spec)
            else:
                self._scatter(ax, spec, self.param_var.get())
        try:
            self.fig.tight_layout()
        except Exception:
            pass
        draw(self.canvas, f"Performance: drawing the {self.view.get().lower()}...")
        self._fill_table(spec, self.param_var.get())

    def _top(self, spec):
        try:
            top = max(1, int(self.top_n.get()))
        except (tk.TclError, ValueError):
            top = 30
        return list(self.ranked(spec).index[:top])

    def _matrix(self, ax, spec):
        rows = self._top(spec)
        cols = [c for c in self.rho.columns if self.n[c].max() > 0]
        if not rows:
            ax.set_axis_off()
            ax.text(0.5, 0.5, f"No correlations with {spec.label}: too few units with both values "
                              f"(min. {self.min_n.get()}).", ha="center", va="center", color="#888",
                    transform=ax.transAxes)
            return
        vals = self.rho.loc[rows, cols].to_numpy(dtype=float)
        cmap = matplotlib.colormaps["RdBu_r"].copy()
        cmap.set_bad(NAN_COLOR)
        im = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, vmin=-1, vmax=1, aspect="auto",
                       interpolation="nearest")
        labels = {s.column: s.label for s in self.data.specs.values()}
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([labels.get(c, c) for c in cols], rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows, fontsize=8)
        sel = cols.index(spec.column) if spec.column in cols else None
        if sel is not None:
            ax.add_patch(Rectangle((sel - 0.5, -0.5), 1, len(rows), fill=False,
                                                      edgecolor="black", lw=1.5))
            ax.get_xticklabels()[sel].set_fontweight("bold")
        if len(rows) * len(cols) <= 600:
            for i, r in enumerate(rows):
                for j, c in enumerate(cols):
                    v = vals[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:+.2f}\n{int(self.n.loc[r, c])}", ha="center", va="center", fontsize=7,
                                color="white" if abs(v) > 0.6 else "black", linespacing=0.9)
        self.fig.colorbar(im, ax=ax, label="Spearman rank correlation (number = units)", shrink=0.8)
        ax.set_title(f"Sensitivity: rows = top {len(rows)} parameters for {spec.label} (boxed), "
                     f"over {len(self.units())} ticked unit(s)", fontsize=10)
        self._cells = (rows, cols)
        self.status.configure(text="Click a cell: that parameter against that spec.")

    def _ranking(self, ax, spec):
        rows = self._top(spec)
        if not rows:
            ax.set_axis_off()
            ax.text(0.5, 0.5, f"No correlations with {spec.label}.", ha="center", va="center", color="#888",
                    transform=ax.transAxes)
            return
        r = self.rho.loc[rows, spec.column].to_numpy(dtype=float)
        n = self.n.loc[rows, spec.column].to_numpy()
        cmap = matplotlib.colormaps["RdBu_r"]
        bars = ax.barh(range(len(rows)), r, color=[cmap((v + 1) / 2) for v in r], edgecolor="#555",
                       linewidth=0.5, picker=True)
        for i, (v, k) in enumerate(zip(r, n)):
            ax.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:+.2f}  n={int(k)}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=7)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(-1.25, 1.25)
        ax.axvline(0, color="#555", lw=0.8)
        ax.set_xlabel(f"Spearman rank correlation with {spec.label}")
        ax.set_title(f"{spec.title}: parameters by |correlation|", fontsize=10)
        ax.grid(axis="x", alpha=0.3)
        self._bars = (bars, rows)
        self.status.configure(text="Click a bar: that parameter against the spec.")

    def _scatter(self, ax, spec, column):
        t = self.data.table
        t = t[t["spectrometer_id"].isin(self.units())]
        if column not in t:
            ax.set_axis_off()
            return
        param = self.data.params[column]
        x = pd.to_numeric(t[column], errors="coerce")
        y = pd.to_numeric(t[spec.column], errors="coerce")
        ok = x.notna() & y.notna()
        for stack, g in t[ok].groupby(t["stack"].fillna("?"), sort=False):
            art = ax.scatter(x[g.index], y[g.index], s=46, color=self.colors.get(stack, "#555"), edgecolor="white",
                             linewidth=0.6, picker=5, label=stack, zorder=3)
            self._points[art] = g
            for i, r in g.iterrows():
                ax.annotate(short_id(r["spectrometer_id"], r["stack"], r["unit"]), (x[i], y[i]),
                            xytext=(4, 4), textcoords="offset points", fontsize=7, color="#333")
        if spec.limit is not None:
            ax.axhline(spec.limit, color=COLORS["fail"], ls=":", lw=1.5, label=f"spec limit {spec.limit:g}")
        tol_lines(ax, param.metric, "x")
        r = self.rho.loc[column, spec.column] if self.rho is not None else np.nan
        k = int(ok.sum())
        ax.set_xlabel(column)
        ax.set_ylabel(spec.title)
        ax.set_title(f"{spec.label} vs {column}\nSpearman r = {r:+.2f}, n = {k}" if np.isfinite(r) else
                     f"{spec.label} vs {column}\nn = {k} (too few units or a constant side for a correlation)",
                     fontsize=10)
        ax.grid(alpha=0.3)
        if self._points or spec.limit is not None:
            ax.legend(fontsize=8)
        missing = t.loc[~ok, "spectrometer_id"].tolist()
        self.status.configure(text=(f"Without both values: {', '.join(missing)}.  " if missing else "")
                              + "Click a point: which unit.")

    # ------------------------------------------------------------ interaction

    def _show_pair(self, column, spec_column=None):
        if spec_column is not None:
            title = next((s.title for s in self.data.specs.values() if s.column == spec_column), None)
            if title in self.specs:
                self.spec_var.set(title)
        self.param_var.set(column)
        self.view.set(VIEWS[2])
        self.redraw()

    def _cell_at(self, event):
        if self._cells is None or event.inaxes is None or event.xdata is None or not self.fig.axes:
            return None
        if event.inaxes is not self.fig.axes[0]:
            return None
        rows, cols = self._cells
        i, j = int(round(event.ydata)), int(round(event.xdata))
        return (rows[i], cols[j]) if 0 <= i < len(rows) and 0 <= j < len(cols) else None

    def _on_click(self, event):
        cell = self._cell_at(event)
        if cell is not None and event.button == 1:
            self._show_pair(*cell)

    def _on_motion(self, event):
        cell = self._cell_at(event)
        if cell is None:
            return
        r, c = cell
        rho = self.rho.loc[r, c]
        label = next((s.label for s in self.data.specs.values() if s.column == c), c)
        self.status.configure(text=f"{r}  vs  {label}:  r = {rho:+.2f}, n = {int(self.n.loc[r, c])}"
                              if np.isfinite(rho) else f"{r}  vs  {label}:  no correlation "
                                                       f"(n = {int(self.n.loc[r, c])})")

    def _on_pick(self, event):
        if self._bars is not None:
            bars, rows = self._bars
            if event.artist in bars.patches:
                self._show_pair(rows[bars.patches.index(event.artist)])
                return
        rows = self._points.get(event.artist)
        if rows is None or not len(event.ind):
            return
        r = rows.iloc[event.ind[0]]
        wafers = ", ".join(f"{c[6:]} {r[c]}" for c in r.index if c.startswith("wafer:") and r[c])
        self.status.configure(text=f"{r['spectrometer_id']} (device {r['unit']}): {wafers or 'no plates linked'}")
        for item in self.tree.get_children():
            if self.tree.set(item, "spectrometer_id") == r["spectrometer_id"]:
                self.tree.selection_set(item)
                self.tree.see(item)

    # ------------------------------------------------------------ table

    def _fill_table(self, spec, column):
        self.tree.delete(*self.tree.get_children())
        if self.data is None or self.data.table.empty:
            self.tree.configure(columns=[])
            return
        t = self.data.table
        cols = [("spectrometer_id", "Spectrometer", 170), ("analysis_used", "Analysis", 260),
                ("linked", "Plates", 50), ("inventory", "Inventory", 70), (performance.FAILED, "Failed checks", 85)]
        if spec is not None:
            cols.append((spec.column, spec.label, 140))
        if column in t:
            cols.append((column, column, 260))
        cols += [(c, c[6:], 105) for c in t if c.startswith("wafer:")]
        self.tree.configure(columns=[c for c, _, _ in cols])
        dpi = style.factor()
        for c, text, width in cols:
            self.tree.heading(c, text=text)
            self.tree.column(c, width=int(width * dpi), anchor="w" if c in performance.TEXT_COLUMNS or
                             c.startswith("wafer:") else "e", stretch=False)
        self.table_lbl.configure(text=f"Units ({len(self.units())} of {len(t)} ticked)"
                                      + (f": failing {spec.label} shaded" if spec is not None else ""))
        for _, r in t.iterrows():
            failed = spec is not None and performance.is_failed(r.get(performance.PASSED + spec.name))
            values = []
            for c, _, _ in cols:
                v = r.get(c)
                values.append("yes" if v is True else "no" if v is False else
                              "" if v is None or (isinstance(v, float) and np.isnan(v)) else
                              fmt(v) if not isinstance(v, str) else v)
            self.tree.insert("", "end", values=values, tags=("fail",) if failed else ())

    def _export(self):
        if self.data is None or self.data.table.empty:
            return
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".csv",
                                            initialfile="spectrometer_vs_metrology.csv",
                                            filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            self.data.table.to_csv(path, index=False)
        except OSError as e:
            messagebox.showerror("Export", f"Could not write {os.path.basename(path)}:\n{e}", parent=self)
            return
        status(f"Wrote {path}")

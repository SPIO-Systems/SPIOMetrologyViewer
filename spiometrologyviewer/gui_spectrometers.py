"""Inventory > Spectrometers: the finished units of a full stack in order, with what was measured on them
while they were built (as in the overview spreadsheet), where they are, and which characterization was
delivered. Data: inventory/spectrometers.csv (inventory.py); characterizations: the project's spectrometer
folder (performance.all_results).

The delivered analysis is picked on the right: the selected unit's analyses with their main results."""
import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd

from . import inventory, performance, project, style, workspace
from .gui import loading

ALL = "All"
LOCATION_COLORS = {"in lab": "#ffffff", "characterized": "#e3e8f4", "shipped to foss": "#dcf2dc",
                   "at foss": "#c8e6c9", "returned": "#fff3c4", "destroyed": "#e0e0e0"}
CHECK = "✓"   # characterized
STAR = "★"    # delivered
ANALYSIS_COLUMNS = [("when", "Analysis", 120), ("session", "Measured", 80), ("acc", "Accuracy [nm]", 70),
                    ("fwhm", "FWHM [nm]", 60), ("stray", "Stray [%]", 60), ("failed", "Failed", 45)]


def _when(name):
    """analysis_20261125-105239 -> 2026-11-25 10:52"""
    m = re.match(r"analysis_(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)", name)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)} {m.group(4)}:{m.group(5)}" if m else name


def _day(session):
    """17013_2_FS02_U07DG_20261119-160326 -> 2026-11-19 (the day it was measured)"""
    m = re.search(r"(\d{4})(\d\d)(\d\d)-\d{6}$", session)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else session


def _num(v, fmt="{:.4g}"):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    return fmt.format(v) if np.isfinite(v) else "-"


class SpectrometersPanel(ttk.Frame):
    """`tab`: the InventoryTab (its _write saves a change and reloads everything)."""

    def __init__(self, master, tab):
        super().__init__(master)
        self.tab = tab
        self.df = None             # spectrometers.csv
        self.analyses = None       # {spectrometer id: [(results.json path, data), ...]}, read once
        self.stack_var = tk.StringVar()
        self.location_var = tk.StringVar(value=ALL)
        proj = project.load(workspace.PROJECT)
        self.units = int(proj.units or 33)
        self.data_folder = proj.spectrometer.get("data")
        self.id_pattern = proj.spectrometer["id_pattern"]
        self._build()

    # ------------------------------------------------------------ layout

    def _build(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(0, 6))
        ttk.Label(bar, text="Stack:").pack(side="left")
        box = ttk.Combobox(bar, textvariable=self.stack_var, state="readonly", width=18)
        box.pack(side="left", padx=(4, 12))
        box.bind("<<ComboboxSelected>>", lambda e: self.fill())
        self.stack_box = box
        ttk.Label(bar, text="Location/Status:").pack(side="left")
        loc = ttk.Combobox(bar, textvariable=self.location_var, values=[ALL] + inventory.LOCATIONS,
                           state="readonly", width=16)
        loc.pack(side="left", padx=4)
        loc.bind("<<ComboboxSelected>>", lambda e: self.fill())
        ttk.Button(bar, text="Edit unit...", command=self._edit).pack(side="left", padx=(12, 0))
        ttk.Button(bar, text="Delivered from calibration folder...", command=self._import_delivered).pack(side="right")
        ttk.Button(bar, text="Import .ods...", command=self._import_ods).pack(side="right", padx=6)

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True)

        left = ttk.Frame(body)
        body.add(left, weight=3)
        cols = [(c, text, w) for c, text, w in inventory.SPECTROMETER_FIELDS]
        frame, self.tree = self.tab._tree(left, cols, show="tree headings", selectmode="browse")
        self.tree.heading("#0", text="Unit")
        self.tree.column("#0", width=style.px(80), stretch=False)
        for c, text, w in cols:   # the long headings of the spreadsheet: wrap them in the tooltip-free way
            self.tree.heading(c, text=text)
            self.tree.column(c, width=style.px(w), stretch=c == "notes", anchor="w")
        for name, color in LOCATION_COLORS.items():
            self.tree.tag_configure("loc " + name, background=color)
        self.tree.tag_configure("summary", background="#f0f0f0", font=style.font(9, "bold"))
        self.tree.tag_configure("characterized", font=style.font(9, "bold"))
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._show_analyses())
        self.tree.bind("<Double-Button-1>", lambda e: self._edit())
        sx = ttk.Scrollbar(left, orient="horizontal", command=self.tree.xview)
        self.tree.configure(xscrollcommand=sx.set)
        sx.pack(side="bottom", fill="x")
        frame.pack(fill="both", expand=True)
        ttk.Label(left, foreground="#666", font=style.font(8), text=(
            f"Bold with {CHECK}: characterized (spectrometer app). {STAR}: a delivered analysis is set. "
            "Double-click a unit to edit it.")).pack(anchor="w", pady=(4, 0))

        right = ttk.LabelFrame(body, text="Delivered analysis", padding=6)
        body.add(right, weight=2)
        self.unit_lbl = ttk.Label(right, font=style.font(10, "bold"), text="Select a unit")
        self.unit_lbl.pack(anchor="w")
        self.delivered_lbl = ttk.Label(right, foreground="#555", wraplength=style.px(420), justify="left")
        self.delivered_lbl.pack(anchor="w", pady=(2, 6))
        f = ttk.Frame(right)
        f.pack(fill="both", expand=True)
        self.an_tree = ttk.Treeview(f, columns=[c for c, _, _ in ANALYSIS_COLUMNS], show="headings",
                                    selectmode="browse", height=8)
        for c, text, w in ANALYSIS_COLUMNS:
            self.an_tree.heading(c, text=text)
            self.an_tree.column(c, width=style.px(w), anchor="w" if c in ("when", "session") else "e")
        self.an_tree.tag_configure("delivered", background="#dcf2dc", font=style.font(9, "bold"))
        sb = ttk.Scrollbar(f, orient="vertical", command=self.an_tree.yview)
        self.an_tree.configure(yscrollcommand=sb.set)
        self.an_tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.an_tree.bind("<Double-Button-1>", lambda e: self._set_delivered())
        btns = ttk.Frame(right)
        btns.pack(fill="x", pady=(6, 0))
        ttk.Button(btns, text="Set as delivered", command=self._set_delivered).pack(side="left")
        ttk.Button(btns, text="Clear", command=lambda: self._set_delivered(clear=True)).pack(side="left", padx=6)
        ttk.Label(right, foreground="#666", font=style.font(8), wraplength=style.px(420), justify="left", text=(
            "Newest first; worst values (accuracy, fitted FWHM), corrected stray light max, failed checks. "
            "The delivered analysis is used by the Performance tab in 'Delivered' mode. "
            "Double-click an analysis to set it.")).pack(anchor="w", pady=(6, 0))

    # ------------------------------------------------------------ data

    def reload(self):
        """Read spectrometers.csv (and the characterizations, the first time) and show them."""
        with loading(f"Inventory: reading {inventory.SPECTROMETERS_CSV.name}..."):
            try:
                self.df = inventory.load_spectrometers()
            except Exception as e:
                messagebox.showerror("Spectrometers", f"Could not read {inventory.SPECTROMETERS_CSV}:\n{e}")
                self.df = pd.DataFrame(columns=inventory.SPECTROMETER_COLUMNS)
        if self.analyses is None:
            self._read_analyses()
        self._fill_stacks()
        self.fill()

    def _read_analyses(self):
        self.analyses = {}
        if self.data_folder is None or not self.data_folder.is_dir():
            return
        with loading(f"Inventory: looking for characterizations in {self.data_folder.name}..."):
            try:
                self.analyses = performance.all_results(self.data_folder)
            except Exception:
                self.analyses = {}

    def _split(self, uid):
        m = re.search(self.id_pattern, uid, re.IGNORECASE)
        return (m.group("stack"), int(m.group("unit"))) if m else (None, None)

    def _fill_stacks(self):
        names = set(self.df["stack"]) if self.df is not None else set()
        stacks = self.tab.stacks
        if stacks is not None:
            names |= {m.group(1) for s in stacks["stack"] if (m := re.match(r"^(.+_FS\d+)", str(s)))}
        names |= {s for s, _ in map(self._split, self.analyses or {}) if s}
        names = sorted(n for n in names if n)
        self.stack_box.configure(values=names)
        if self.stack_var.get() not in names and names:
            self.stack_var.set(names[-1])

    def _row(self, stack, unit):
        if self.df is None:
            return {}
        sel = self.df[(self.df["stack"] == stack) & (self.df["unit"] == str(unit))]
        return sel.iloc[0].to_dict() if len(sel) else {}

    def fill(self):
        """The units of the selected stack, 1 ... units, with Mean and Std rows under them."""
        t = self.tree
        keep = t.selection()
        t.delete(*t.get_children())
        stack = self.stack_var.get()
        if not stack:
            return
        rows = {u: self._row(stack, u) for u in range(1, self.units + 1)}
        extra = sorted(int(u) for u in self.df.loc[self.df["stack"] == stack, "unit"] if str(u).isdigit()
                       and int(u) > self.units) if self.df is not None else []
        rows.update({u: self._row(stack, u) for u in extra})
        curing = any(r.get(c) for r in rows.values() for c in inventory.CURING_FIELDS)
        t["displaycolumns"] = [c for c, _, _ in inventory.SPECTROMETER_FIELDS
                               if curing or c not in inventory.CURING_FIELDS]
        want = self.location_var.get()
        for u, r in rows.items():
            loc = r.get("location_status", "")
            if want != ALL and loc.lower() != want.lower():
                continue
            uid = inventory.spectrometer_id(stack, u)
            characterized = uid in (self.analyses or {})
            text = f"{u}  {CHECK}" if characterized else str(u)
            values = [r.get(c, "") for c, _, _ in inventory.SPECTROMETER_FIELDS]
            i = [c for c, _, _ in inventory.SPECTROMETER_FIELDS].index("delivered_analysis")
            if values[i]:
                values[i] = f"{STAR} {_when(values[i])}"
            tags = ["loc " + loc.lower()] if loc.lower() in LOCATION_COLORS else []
            tags += ["characterized"] if characterized else []
            t.insert("", "end", iid=f"{stack}|{u}", text=text, values=values, tags=tags)
        if want == ALL:
            for label, fn in (("Mean", np.mean), ("Std", lambda v: np.std(v, ddof=1) if len(v) > 1 else np.nan)):
                vals = []
                for c, _, _ in inventory.SPECTROMETER_FIELDS:
                    nums = [inventory.number(r.get(c)) for r in rows.values()]
                    nums = [x for x in nums if x is not None]
                    vals.append(_num(fn(nums)) if c in inventory.NUMERIC_FIELDS and nums else "")
                t.insert("", "end", iid=f"summary|{label}", text=label, values=vals, tags=("summary",))
        if keep and t.exists(keep[0]):
            t.selection_set(keep[0])
            t.see(keep[0])
        self._show_analyses()

    def _selected(self):
        sel = self.tree.selection()
        if not sel or sel[0].startswith("summary|"):
            return None, None
        stack, unit = sel[0].split("|")
        return stack, int(unit)

    # ------------------------------------------------------------ delivered analysis

    def _show_analyses(self):
        self.an_tree.delete(*self.an_tree.get_children())
        stack, unit = self._selected()
        if stack is None:
            self.unit_lbl.configure(text="Select a unit")
            self.delivered_lbl.configure(text="")
            return
        uid = inventory.spectrometer_id(stack, unit)
        delivered = self._row(stack, unit).get("delivered_analysis", "")
        runs = (self.analyses or {}).get(uid, [])
        self.unit_lbl.configure(text=uid)
        if not runs:
            self.delivered_lbl.configure(text=(
                "Not characterized: no analysis of this unit in the spectrometer folder."
                if self.data_folder else "No spectrometer folder: set `spectrometer: data:` in project.yaml.")
                + (f"\nDelivered: {delivered}" if delivered else ""))
            return
        found = any(p.parent.name == delivered for p, _ in runs)
        self.delivered_lbl.configure(text=(
            f"Delivered: {_when(delivered)} ({delivered})" if found else
            f"Delivered: {delivered} - not in the spectrometer folder" if delivered else
            "No delivered analysis set: the Performance tab uses the newest one in 'Delivered' mode too."))
        for path, data in reversed(runs):
            name = path.parent.name
            checks = [c for c in data.get("checks") or [] if isinstance(c, dict)]
            stray = next((c.get("value") for c in checks if c.get("name") == "straylight_corrected_max_percent"), None)
            self.an_tree.insert("", "end", iid=name, tags=("delivered",) if name == delivered else (), values=(
                (f"{STAR} " if name == delivered else "") + _when(name), _day(path.parent.parent.name),
                _num((data.get("accuracy_nm") or {}).get("max")), _num((data.get("fwhm_fit_nm") or {}).get("max")),
                _num(stray), sum(c.get("passed") is False for c in checks)))

    def _set_delivered(self, clear=False):
        stack, unit = self._selected()
        if stack is None:
            messagebox.showinfo("Delivered analysis", "Select a unit first.")
            return
        name = ""
        if not clear:
            sel = self.an_tree.selection()
            if not sel:
                messagebox.showinfo("Delivered analysis", "Select one of the unit's analyses first.")
                return
            name = sel[0]
        self.tab._write(lambda: inventory.set_spectrometer(stack, unit, delivered_analysis=name))

    # ------------------------------------------------------------ editing, import

    def _edit(self):
        stack, unit = self._selected()
        if stack is None:
            messagebox.showinfo("Spectrometers", "Select a unit first.")
            return
        SpectrometerDialog(self, stack, unit, self._row(stack, unit))

    def save(self, stack, unit, fields):
        """From SpectrometerDialog. True if it was saved."""
        return self.tab._write(lambda: inventory.set_spectrometer(stack, unit, **fields))

    def _import_ods(self):
        path = filedialog.askopenfilename(parent=self, title="Spectrometer overview spreadsheet (one sheet per stack)",
                                          filetypes=[("OpenDocument spreadsheet", "*.ods"), ("All", "*.*")])
        if not path:
            return
        try:
            with loading("Inventory: reading the spreadsheet..."):
                found = inventory.read_ods(path)
        except Exception as e:
            messagebox.showerror("Import .ods", f"Could not read {path}:\n{e}", parent=self)
            return
        stacks = sorted({s for s, _ in found})
        if not found or not messagebox.askokcancel(
                "Import .ods", f"{len(found)} units of {', '.join(stacks)}.\nFill in the empty fields of "
                "spectrometers.csv with them? Values already there are kept.", parent=self):
            return
        changed = []
        if self.tab._write(lambda: changed.append(inventory.import_ods(path))):
            messagebox.showinfo("Import .ods", f"{changed[0]} unit(s) filled in.", parent=self)

    def _import_delivered(self):
        folder = filedialog.askdirectory(parent=self, title="Delivered calibration files (one folder per unit, "
                                                            "with its analysis_<time> folder)")
        if not folder:
            return
        found = inventory.delivered_in(folder)
        if not found:
            messagebox.showinfo("Delivered", "No <unit>/analysis_<time> folders in it.", parent=self)
            return
        names = ", ".join(inventory.spectrometer_id(s, u) for s, u in sorted(found))
        if not messagebox.askokcancel(
                "Delivered", f"Set the delivered analysis of {names} (where none is set yet), and their "
                "Location/Status to 'Shipped to FOSS' where empty?", parent=self):
            return
        changed = []
        if self.tab._write(lambda: changed.append(inventory.import_delivered(folder))):
            messagebox.showinfo("Delivered", f"{changed[0]} unit(s) changed.", parent=self)


class SpectrometerDialog(tk.Toplevel):
    """Edit the fields of one unit (not the delivered analysis: that is picked in the panel)."""

    def __init__(self, panel, stack, unit, row):
        super().__init__(panel)
        self.panel, self.stack, self.unit = panel, stack, unit
        self.title(f"{inventory.spectrometer_id(stack, unit)}")
        self.transient(panel.winfo_toplevel())
        f = ttk.Frame(self, padding=12)
        f.pack(fill="both", expand=True)
        self.vars = {}
        fields = [(c, text) for c, text, _ in inventory.SPECTROMETER_FIELDS if c != "delivered_analysis"]
        for i, (c, text) in enumerate(fields):
            ttk.Label(f, text=text + ":").grid(row=i, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=row.get(c, ""))
            if c == "location_status":   # common values, or anything typed
                w = ttk.Combobox(f, textvariable=var, values=inventory.LOCATIONS, width=48)
            else:
                w = ttk.Entry(f, textvariable=var, width=80 if c == "notes" else 50)
            w.grid(row=i, column=1, sticky="ew", padx=(8, 0), pady=2)
            self.vars[c] = var
        f.columnconfigure(1, weight=1)
        btns = ttk.Frame(f)
        btns.grid(row=len(fields), column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side="right")
        ttk.Button(btns, text="Save", command=self._ok).pack(side="right", padx=6)
        self.bind("<Return>", lambda e: self._ok())
        self.bind("<Escape>", lambda e: self.destroy())
        self.grab_set()

    def _ok(self):
        fields = {c: v.get().strip() for c, v in self.vars.items()}
        if self.panel.save(self.stack, self.unit, fields):
            self.destroy()

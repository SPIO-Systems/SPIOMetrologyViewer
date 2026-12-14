"""Fonts and text size of the GUI, the same on every platform.

The text size is per PC (settings.yaml `text_scale`, chosen in the project bar): many Linux laptops
have a dense screen that X still reports as 96 dpi, so text drawn for 96 dpi is tiny there. Windows
scales by itself, so it defaults to 100 %, Linux to 130 %.

Fonts are picked from what is installed: Segoe UI / Consolas (Windows), else Noto / DejaVu (Linux).
A font that isn't installed would be replaced by fontconfig with any font (Cantarell on Mint).

    style.apply(root)           once, right after tk.Tk()
    style.font(9, "bold")       a font tuple at the text size
    style.mono(9)               the same, monospaced
    style.px(320)               a width in px (at 96 dpi and 100 %) on this screen at the text size
    style.fig_dpi()             dpi of the matplotlib figures in the GUI
"""
import sys
from tkinter import font as tkfont, ttk

from . import workspace

SIZES = [1.0, 1.15, 1.3, 1.5, 1.75]
DEFAULT_SCALE = 1.0 if sys.platform.startswith("win") else 1.3
UI_FONTS = ("Segoe UI", "Noto Sans", "DejaVu Sans", "Ubuntu", "Liberation Sans", "Helvetica")
MONO_FONTS = ("Consolas", "DejaVu Sans Mono", "Noto Sans Mono", "Ubuntu Mono", "Liberation Mono", "Courier")
BASE_PT = 9          # size of normal text at 100 %
FIGURE_ZOOM = 0.75   # matplotlib text in the GUI figures, relative to 1:1 at 100 % (more fits)


def _scale():
    try:
        v = float(workspace.setting("text_scale", DEFAULT_SCALE))
    except (TypeError, ValueError):
        v = DEFAULT_SCALE
    return min(max(v, 0.75), 2.5)


SCALE = _scale()
UI = UI_FONTS[0]
MONO = MONO_FONTS[0]
DPI = 96.0


def pt(size):
    """`size` (in points at 100 %) at the text size."""
    return max(1, round(size * SCALE))


def font(size=BASE_PT, weight="normal"):
    return (UI, pt(size), weight)


def mono(size=BASE_PT, weight="normal"):
    return (MONO, pt(size), weight)


def factor():
    """Screen px per px at 96 dpi and 100 %."""
    return DPI / 96 * SCALE


def px(n):
    return int(round(n * factor()))


def fig_dpi():
    return DPI * FIGURE_ZOOM * SCALE


def apply(root):
    """Pick the fonts, size Tk's named fonts (used by every widget without a font of its own), the tree
    rows and the notebook tabs."""
    global UI, MONO, DPI
    DPI = root.winfo_fpixels("1i")
    families = set(tkfont.families(root))
    UI = next((f for f in UI_FONTS if f in families), UI)
    MONO = next((f for f in MONO_FONTS if f in families), MONO)
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkTooltipFont", "TkCaptionFont",
                 "TkSmallCaptionFont", "TkIconFont"):
        try:
            tkfont.nametofont(name, root).configure(family=UI, size=pt(BASE_PT))
        except Exception:   # a named font this Tk doesn't have
            pass
    for name, family, weight in (("TkHeadingFont", UI, "bold"), ("TkFixedFont", MONO, "normal")):
        try:
            tkfont.nametofont(name, root).configure(family=family, size=pt(BASE_PT), weight=weight)
        except Exception:
            pass
    line = tkfont.nametofont("TkDefaultFont", root).metrics("linespace")
    st = ttk.Style(root)
    st.configure("Treeview", rowheight=line + px(4))
    st.configure("Plate.TNotebook.Tab", font=font(11, "bold"), padding=(px(14), px(4)))
    st.configure("Type.TNotebook.Tab", font=font(10, "bold"), padding=(px(10), px(3)))
    st.configure("Bold.TCheckbutton", font=font(9, "bold"))
    root.option_add("*Font", "TkDefaultFont")   # classic tk widgets (Text, Listbox, Scale) too
    import matplotlib
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = [UI, "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False   # not every font has the minus sign U+2212

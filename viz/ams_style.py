"""ams_style.py — shared AMS (JTECH) figure style for the SESP-WFE paper figures.

    import ams_style as ams
    ams.use()
    info = "Fold 00; sensors: rake; ..."
    fig, body, key = ams.figure(ams.W2, body_h=3.0, key_h=ams.key_height(9, ncol=5, info=info))
    ax = body.subplots(1, 2)
    ...
    ams.key_strip(key, handles, labels, info=info, ncol=5)
    ams.save(fig, figdir / "perf_fold00_rake_s010", body=body)

Conventions (AMS author guide, applied to every paper figure):
  * Sizes are final print sizes: single column 19 pc (3.17 in), 1.5 column 27 pc (4.5 in),
    full page 39 pc (6.5 in). Text is sans-serif (Helvetica clone: Nimbus Sans), 8 pt labels and
    7 pt tick labels at that size — never scaled down afterwards.
  * No titles. Panels are labelled (a), (b), …; everything else goes in the caption.
  * Units in AMS exponent form: m s$^{-1}$, not m/s. Axis labels in sentence case.
  * One colour, line width and marker per method, shared by every figure (METHOD below).
    Okabe–Ito colours (colour-blind safe); the proposed method (ROKF + rep) is drawn heaviest
    and on top.
  * Legends and run metadata that would crowd the axes go in a "key strip" under a dashed rule
    at the bottom of the figure. save() writes the full figure (<stem>.png/.pdf, for review)
    and the figure without the strip (<stem>_body.pdf/.png, for the manuscript); the strip's
    content then belongs in the caption.
"""
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

W1, W15, W2 = 19 / 6, 27 / 6, 39 / 6   # AMS figure widths (in): 19, 27, 39 picas
MAX_H = 9.0                            # usable page depth (in)
MS = r"m s$^{-1}$"                     # AMS unit string for wind speed

FONT = ["Nimbus Sans", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]

# method → label, colour, line width, z-order, marker. Order = legend / axis order.
METHOD = {
    "rokf_rep":    dict(label="ROKF + rep",          color="#D55E00", lw=1.2, z=10, marker="o"),
    "rokf_norep":  dict(label="ROKF, no rep",        color="#E69F00", lw=0.8, z=8,  marker="v"),
    "rokf_single": dict(label="ROKF, single-run basis", color="#882255", lw=0.8, z=8, marker="<"),
    "rokf_static": dict(label="Static POD + rep",    color="#CC79A7", lw=0.8, z=7,  marker="D"),
    "enoi":        dict(label="EnOI",                color="#0072B2", lw=0.8, z=9,  marker="s"),
    "enkf":        dict(label="EnKF",                color="#009E73", lw=0.8, z=5,  marker="^"),
    "library":     dict(label="Library",             color="#56B4E9", lw=0.8, z=4,  marker="P"),
    "obs_mean":    dict(label="Obs. mean",           color="#999933", lw=0.8, z=3,  marker="X"),
    "prior_mean":  dict(label="Prior mean",          color="#666666", lw=0.8, z=2,  marker="h"),
    "pod_oracle":  dict(label=r"Rank-$r$ projection", color="#000000", lw=0.9, z=11, marker="."),
}
ORDER = list(METHOD)
LABEL = {m: v["label"] for m, v in METHOD.items()}
COLOR = {m: v["color"] for m, v in METHOD.items()}


def use():
    """Apply the AMS rcParams. Call once before making figures."""
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT, "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False, "legend.handlelength": 1.8,
        "mathtext.fontset": "custom", "mathtext.rm": FONT[0], "mathtext.it": f"{FONT[0]}:italic",
        "mathtext.bf": f"{FONT[0]}:bold", "mathtext.sf": FONT[0], "mathtext.cal": FONT[0],
        "mathtext.fallback": "cm",
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelpad": 2.5, "axes.formatter.use_mathtext": True, "axes.unicode_minus": True,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.minor.size": 1.6, "ytick.minor.size": 1.6, "xtick.major.pad": 2, "ytick.major.pad": 2,
        "lines.linewidth": 0.8, "lines.markersize": 3.5, "patch.linewidth": 0.6,
        "figure.dpi": 100, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03,
    })


def line(m, **kw):
    """Plot kwargs for method m (line plots)."""
    s = METHOD[m]
    d = dict(color=s["color"], lw=s["lw"], zorder=s["z"], label=s["label"],
             ls=":" if m == "pod_oracle" else "-")
    d.update(kw)
    return d


def handles(meths, marker=False):
    """Legend proxies for a method list (same look as line())."""
    h = [Line2D([], [], **line(m, marker=METHOD[m]["marker"] if marker else None,
                               ms=3.5, lw=max(METHOD[m]["lw"], 1.0))) for m in meths]
    return h, [LABEL[m] for m in meths]


def figure(width, body_h, key_h=0.0):
    """Figure split into a body (the plot) and, if key_h > 0, a croppable key strip below it.
    Returns (fig, body, key); key is None without a strip. Heights in inches."""
    fig = plt.figure(figsize=(width, body_h + key_h), layout="constrained")
    if key_h <= 0:
        return fig, fig, None
    body, key = fig.subfigures(2, 1, height_ratios=[body_h, key_h], hspace=0)
    return fig, body, key


def _visible_len(s):
    return len(re.sub(r"\\[A-Za-z]+|[${}^_]", "", s))


def wrap_info(info, width=W2):
    """Greedy-wrap a '; '-separated metadata string to the figure width (keeps explicit \\n)."""
    if not info:
        return ""
    per_line = int(width * 72 / 3.5)          # ~3.5 pt per character at 6.5 pt
    out = []
    for para in info.split("\n"):
        cur = ""
        for part in para.split("; "):
            cand = f"{cur}; {part}" if cur else part
            if cur and _visible_len(cand) > per_line:
                out.append(cur + ";")
                cur = part
            else:
                cur = cand
        out.append(cur)
    return "\n".join(out)


def key_height(n_entries=0, ncol=5, info=None, width=W2):
    """Height (in) of a key strip holding n_entries legend entries in ncol columns and the
    metadata string info (wrapped as key_strip will wrap it)."""
    rows = -(-n_entries // ncol) if n_entries else 0
    lines = wrap_info(info, width).count("\n") + 1 if info else 0
    return 0.12 + 0.16 * rows + 0.12 * lines


def key_strip(key, handles=None, labels=None, info=None, ncol=5):
    """Fill the key strip: dashed crop rule, legend (if given), then a grey metadata line."""
    if key is None:
        return
    key.add_artist(Line2D([0.01, 0.99], [0.985, 0.985], transform=key.transSubfigure,
                          color="0.6", lw=0.5, ls=(0, (4, 3))))
    if handles:
        key.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 0.95),
                   columnspacing=1.4, handletextpad=0.5, borderaxespad=0)
    if info:
        key.text(0.5, 0.04, wrap_info(info, key.figure.get_figwidth()), ha="center", va="bottom", fontsize=6.5, color="0.35",
                 transform=key.transSubfigure)


def panel_labels(axs, start=0, inside=False):
    """(a), (b), … at the upper left of each axes."""
    for i, a in enumerate(axs):
        lab = f"({chr(ord('a') + start + i)})"
        if inside:
            a.text(0.02, 0.97, lab, transform=a.transAxes, ha="left", va="top",
                   bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8))
        else:
            a.text(0, 1.03, lab, transform=a.transAxes, ha="left", va="bottom")


def log_ticks(ax, axis="y"):
    """Plain-number labels (0.2, 0.5, 1, 2, ...) on a log axis spanning < 2.5 decades;
    10^n labels on wider ones. Call after the data are plotted."""
    import matplotlib.ticker as mt
    a = ax.yaxis if axis == "y" else ax.xaxis
    lo, hi = ax.get_ylim() if axis == "y" else ax.get_xlim()
    ratio = hi / lo
    if ratio < 300:
        subs = (1, 2, 5) if ratio < 100 else (1, 3)
        a.set_major_locator(mt.LogLocator(base=10, subs=subs))
        a.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
        a.set_minor_formatter(mt.NullFormatter())


def unity(ax, axis="y"):
    """Reference line at 1 (consistency / calibration target)."""
    (ax.axhline if axis == "y" else ax.axvline)(1, color="0.25", lw=0.6, ls="--", zorder=1)


def save(fig, stem, body=None):
    """Write <stem>.png/.pdf (full) and, if body is a subfigure, <stem>_body.png/.pdf
    (key strip cropped off)."""
    stem = str(stem)
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}")
    if body is not None and body is not fig:
        fig.canvas.draw()
        bb = body.bbox.transformed(fig.dpi_scale_trans.inverted())
        for ext in ("png", "pdf"):
            fig.savefig(f"{stem}_body.{ext}", bbox_inches=bb)
    plt.close(fig)

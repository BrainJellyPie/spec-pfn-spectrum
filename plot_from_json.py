"""Figures 2 to 6, drawn from results/figure_data.json. Panels are placed in inches on a canvas 18 in wide. Output:
figures/
"""

import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

# type scale for an 18 in canvas printed at 183 mm (x0.4): titles 8.8 pt, axis labels 8.4 pt, ticks and keys 8 pt
FS_T, FS_L, FS_S, FS_LET = 22, 21, 20, 27
LW_F, LW_B, LW_O, LW_R = 4.4, 2.8, 1.8, 2.0  # focal, named baseline, other baseline, reference line
MS_F = 13
S_F, S_B = 230, 150  # scatter areas: focal, other
W = 18.0
plt.rcParams.update(
    {
        "font.size": FS_L,
        "axes.labelsize": FS_L,
        "axes.titlesize": FS_T,
        "xtick.labelsize": FS_S,
        "ytick.labelsize": FS_S,
        "legend.fontsize": FS_S,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "font.family": "Inter",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Inter",
        "mathtext.it": "Inter:italic",
        "mathtext.bf": "Inter:bold",
        "axes.labelcolor": "#1F2430",
        "text.color": "#1F2430",
        "axes.labelpad": 5,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.bbox": "standard",
    }
)
FD = json.load(open(os.environ.get("SPEC_OUT", "results") + "/figure_data.json"))
FUN = ["log effective rank", "log d90"]
INK, MUTED, GRID, TRACK = "#1F2430", "#5F636B", "#E9E5DC", "#DCD7CB"
FOCAL = "#7A1F3D"
COL = {
    "Spec-PFN": FOCAL,
    "Plug-in": "#C8923A",
    "Ledoit-Wolf": "#7FA6C4",
    "OAS": "#BCC7D1",
    "Nonlinear shrinkage": "#4C7F73",
    "Cross-validated PCA": "#BFA288",
    "Half-sample jackknife": "#B3B894",
    "Richardson extrapolation": "#8B8791",
    "Kong-Valiant": "#2C4A73",
    "Bootstrap bias correction": "#C9A3A9",
    "Simulation-based inversion": "#5A4E46",
    "Reciprocal extrapolation": "#7C6A9C",
}
MK = {
    "Spec-PFN": "o",
    "Plug-in": "s",
    "Ledoit-Wolf": "P",
    "Nonlinear shrinkage": "^",
    "Richardson extrapolation": "v",
    "Kong-Valiant": "D",
    "Simulation-based inversion": "X",
    "Reciprocal extrapolation": "h",
}
MSIZE = {
    "Spec-PFN": 13,
    "Plug-in": 10,
    "Ledoit-Wolf": 12.5,
    "Nonlinear shrinkage": 12.5,
    "Richardson extrapolation": 12.5,
    "Kong-Valiant": 10.5,
    "Simulation-based inversion": 11.5,
    "Reciprocal extrapolation": 13,
}
OTHER = "#C4C0B7"  # estimators not named in a figure's key
HL = ["Kong-Valiant", "Reciprocal extrapolation", "Nonlinear shrinkage", "Plug-in", "Richardson extrapolation"]
NAME = {
    "Spec-PFN": "Spec-PFN",
    "Plug-in": "plug-in",
    "Ledoit-Wolf": "Ledoit–Wolf",
    "OAS": "OAS",
    "Nonlinear shrinkage": "nonlinear shrinkage",
    "Cross-validated PCA": "CV-PCA",
    "Half-sample jackknife": "half-sample jackknife",
    "Richardson extrapolation": "Richardson extrapolation",
    "Kong-Valiant": "Kong–Valiant",
    "Bootstrap bias correction": "bootstrap bias correction",
    "Simulation-based inversion": "simulation-based inversion",
    "Reciprocal extrapolation": "reciprocal extrapolation",
}
BASE = [k for k in COL if k != "Spec-PFN"]
MOD = {
    "images: pixels": ("#5F636B", "s", "image pixels"),
    "random features": ("#4F84A6", "D", "random features"),
    "trained network layers": ("#C0643C", "o", "trained MLPs"),
    "tabular": ("#8C6B2F", "P", "tabular"),
    "word embeddings": ("#4C7F73", "^", "word vectors"),
    "pretrained vision network": ("#A64B62", "h", "ResNet-18"),
    "pretrained language model": ("#C8A03A", "v", "MiniLM"),
}
CURVES = [
    ("ResNet-18 (ImageNet) CIFAR-10 layer4.1 output", "ResNet-18 final block"),
    ("MiniLM-L6 sentence embeddings, AG News articles", "MiniLM sentence embeddings"),
    ("word2vec GoogleNews-300 vectors", "word2vec word vectors"),
]


# ---------------------------------------- helpers
def mix(c, t, w="white"):
    c, w = np.array(to_rgb(c)), np.array(to_rgb(w))
    return tuple(w + (c - w) * t)


def text_color(c, target=4.6):
    """darken a line colour until text in it has enough contrast on white."""
    lum = lambda v: float(
        np.dot([0.2126, 0.7152, 0.0722], [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v])
    )
    v = np.array(to_rgb(c))
    while 1.05 / (lum(v) + 0.05) < target:
        v = v * 0.96
    return tuple(v)


def panel(fig, x, y, w, h, grid="y"):
    """axes placed in inches (y from the top); open frame with left and bottom spines and a hairline grid."""
    H = fig.get_figheight()
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
        ax.spines[s].set_linewidth(1.5)
        ax.spines[s].set_position(("outward", 6))
    ax.tick_params(colors=MUTED, labelcolor="#33363E", width=1.5, length=7)
    ax.tick_params(which="minor", length=0)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=1.0, zorder=0)
    ax.set_axisbelow(True)
    return ax


def names(ax, labels, **kw):
    """category names on the vertical axis, centred on their rows, without an axis line."""
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, va="center", **kw)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def header(fig, x, y, s, title):
    """panel letter and title on one baseline, at the left edge of the panel's column."""
    H = fig.get_figheight()
    fig.text(x / W, 1 - y / H, s, fontsize=FS_LET, fontweight="bold", color=INK, ha="left", va="baseline")
    fig.text((x + 0.42) / W, 1 - y / H, title, fontsize=FS_T, fontweight="medium", color=INK, ha="left", va="baseline")


def ylab(fig, ax, x, s):
    """rotated axis label at a fixed distance from the column edge."""
    b = ax.get_position()
    fig.text(x / W, (b.y0 + b.y1) / 2, s, rotation=90, fontsize=FS_L, color=INK, ha="left", va="center")


def fmt_num(v):
    return f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"


def log_axis(ax, axis, ticks, lim=None):
    getattr(ax, f"set_{axis}scale")("log")
    t = ax.yaxis if axis == "y" else ax.xaxis
    t.set_major_locator(FixedLocator(ticks))
    t.set_major_formatter(FuncFormatter(lambda v, _: fmt_num(v)))
    t.set_minor_locator(NullLocator())
    t.set_minor_formatter(NullFormatter())
    if lim:
        getattr(ax, f"set_{axis}lim")(*lim)


def line(ax, x, y, k, color=None, z=None, **kw):
    """one estimator: own colour and marker; a white casing keeps crossing lines apart."""
    f = k == "Spec-PFN"
    lw, z, c = LW_F if f else LW_B, z or (6 if f else 4), color or COL[k]
    ax.plot(x, y, color="white", lw=lw + 1.8, zorder=z)
    ax.plot(x, y, color=c, lw=lw, zorder=z + 0.1)
    return ax.plot(
        x, y, color=c, lw=0, marker=MK[k], ms=MSIZE[k], mec="white", mew=1.2 if f else 0.9, zorder=z + 0.2, **kw
    )[0]


def band(ax, x, lo, hi, color, a=0.18):
    ax.fill_between(x, lo, hi, color=color, alpha=a, lw=0, zorder=2)


def reference(ax, x, y):
    """population value: a wide pale track under a dashed line, visible where an estimate runs along it."""
    ax.plot(x, y, color=TRACK, lw=10, zorder=1.5, solid_capstyle="butt")
    ax.plot(x, y, color=INK, lw=LW_R, ls=(0, (4, 2.2)), zorder=5, dash_capstyle="butt")


def key(k):
    f = k == "Spec-PFN"
    return Line2D([], [], color=COL[k], lw=LW_F if f else LW_B, marker=MK[k], ms=MSIZE[k], mec="white", mew=1.0)


def method_key(fig, y, keys, ncol, others=False, x=0.12, width=17.76):
    """one key for the whole figure, above the panels."""
    H = fig.get_figheight()
    hs, ls = [key(k) for k in keys], [NAME[k] for k in keys]
    if others:
        hs.append(Line2D([], [], color=OTHER, lw=LW_O + 0.6))
        ls.append("other classical estimators")
    hs.append(
        (
            Line2D([], [], color=TRACK, lw=10, solid_capstyle="butt"),
            Line2D([], [], color=INK, lw=LW_R, ls=(0, (4, 2.2))),
        )
    )
    ls.append("population value")
    leg = fig.legend(
        hs,
        ls,
        loc="upper left",
        bbox_to_anchor=(x / W, 1 - y / H, width / W, 0),
        mode="expand",
        ncol=ncol,
        frameon=False,
        fontsize=FS_S,
        handlelength=1.9,
        handletextpad=0.5,
        columnspacing=1.0,
        labelspacing=0.45,
        borderaxespad=0,
        borderpad=0,
        handler_map={tuple: HandlerTuple(ndivide=1, pad=0)},
    )
    for t, k in zip(leg.get_texts(), ls):
        t.set_color(INK)
        if k == "Spec-PFN":
            t.set_fontweight("semibold")
            t.set_color(FOCAL)
    return leg


def leader_labels(ax, x0, x1, ys, keys, gap, colors=None, names=None):
    """labels right of the axes, spread to a minimum distance (in axes heights) and joined to the line ends by thin
    leaders.
    """
    tr = ax.transData + ax.transAxes.inverted()
    p = np.array([tr.transform((x0, y))[1] for y in ys])
    o = np.argsort(p)
    q = p[o].copy()
    for _ in range(300):
        for i in range(1, len(q)):
            d = gap - (q[i] - q[i - 1])
            if d > 1e-6:
                q[i] += d / 2
                q[i - 1] -= d / 2
    xa = tr.transform((x0, ys[0]))[0]
    for j, i in enumerate(o):
        c = (colors or COL)[keys[i]]
        ax.plot(
            [xa + 0.03, x1 - 0.015],
            [p[i], q[j]],
            transform=ax.transAxes,
            color=mix(c, 0.6),
            lw=1.5,
            clip_on=False,
            zorder=1,
        )
        ax.text(
            x1,
            q[j],
            (names or NAME)[keys[i]],
            transform=ax.transAxes,
            color=text_color(c),
            fontsize=FS_S,
            ha="left",
            va="center",
            fontweight="semibold" if keys[i] == "Spec-PFN" else "normal",
        )


# ======================================== Fig. 2: synthetic populations
def fig2(path):
    maps, syn = FD["bias_maps"], FD["synthetic"][FUN[0]]
    fig = plt.figure(figsize=(W, 10.1))
    ns = np.array(maps["ns"])
    pn = maps["p"] / ns
    al = np.array(maps["exponents"])
    lp = np.log(pn)
    xe = np.exp(np.r_[lp[0] + (lp[0] - lp[1]) / 2, (lp[:-1] + lp[1:]) / 2, lp[-1] - (lp[-2] - lp[-1]) / 2])
    ye = np.r_[al[0] - 0.1, (al[:-1] + al[1:]) / 2, al[-1] + 0.1]
    cm = LinearSegmentedColormap.from_list(
        "div", ["#1F3A5F", "#5B82A8", "#C3D2E0", "#FFFFFF", "#EBC9C1", "#B5564B", "#6E1A28"]
    )
    x0, w, g, y0, h = 1.42, 4.68, 0.34, 0.72, 3.24
    for i, (k, t) in enumerate(
        (("Plug-in", "Plug-in estimate"), ("Nonlinear shrinkage", "Nonlinear shrinkage"), ("Spec-PFN", "Spec-PFN"))
    ):
        x = x0 + i * (w + g)
        ax = panel(fig, x, y0, w, h, grid=None)
        m = ax.pcolormesh(
            xe,
            ye,
            np.array(maps["bias"][k]),
            cmap=cm,
            vmin=-1.2,
            vmax=1.2,
            shading="flat",
            rasterized=True,
            edgecolors="#EFEBE2",
            linewidth=0.8,
        )
        log_axis(ax, "x", [0.3, 1, 3, 10], (xe.min(), xe.max()))
        ax.set_yticks([0, 0.5, 1, 1.5, 2])
        ax.set_ylim(ye[0], ye[-1])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_position(("outward", 0))
            s.set_color("#8A8D93")
            s.set_linewidth(1.3)
        ax.set_xlabel(r"units per item, $p/n$")
        if i:
            ax.set_yticklabels([])
        else:
            ylab(fig, ax, 0.12, r"spectral decay $a$")
        header(fig, 0.12 if i == 0 else x, 0.48, "abc"[i], t)
        ax.text(
            0.022,
            0.955,
            f"RMSE {maps['rmse'][k]:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=FS_S,
            fontweight="semibold",
            path_effects=[pe.withStroke(linewidth=5, foreground="white")],
            zorder=6,
        )
    H = fig.get_figheight()
    cax = fig.add_axes([16.42 / W, 1 - (y0 + h) / H, 0.26 / W, h / H])
    cb = fig.colorbar(m, cax=cax, extend="both", extendfrac=0.04)
    cb.set_ticks([-1.2, -0.6, 0, 0.6, 1.2])
    cb.set_ticklabels(["−1.2", "−0.6", "0", "0.6", "1.2"])
    cb.outline.set_visible(False)
    cax.tick_params(labelsize=FS_S, colors=MUTED, labelcolor="#33363E", width=1.5, length=5)
    fig.text(
        17.86 / W,
        1 - (y0 + h / 2) / H,
        "bias, log effective rank",
        rotation=90,
        fontsize=FS_L,
        color=INK,
        ha="right",
        va="center",
    )
    # d: by population family (horizontal, so that the family names stay upright)
    y0, h = 5.66, 3.44
    ax = panel(fig, 2.22, y0, 5.75, h, grid="x")
    KN = {
        "gauss": "Gaussian",
        "t5": r"Student-$t$",
        "elliptical": "elliptical",
        "sparse": "sparse",
        "cluster": "clusters",
        "relu": "ReLU",
        "binfactor": "binary factor",
        "deepnet": "deep networks",
        "conv": "convolutional",
        "tabular": "tabular",
    }
    bk = syn["by_family"]
    best = {k: min(v for b, v in bk[k].items() if b != "Spec-PFN") for k in bk}
    order = sorted(bk, key=best.get)
    DARK = "#33363E"
    for i, k in enumerate(order):
        ax.plot([bk[k]["Spec-PFN"], bk[k]["Plug-in"]], [i, i], color="#CFCBC3", lw=2.4, zorder=1)
        ax.scatter(
            [bk[k]["Plug-in"]],
            [i],
            s=S_B,
            color=COL["Plug-in"],
            marker=MK["Plug-in"],
            zorder=3,
            edgecolor="white",
            lw=1.2,
        )
        ax.scatter([best[k]], [i], s=S_B, color=DARK, marker="d", zorder=3, edgecolor="white", lw=1.2)
        ax.scatter([bk[k]["Spec-PFN"]], [i], s=S_F, color=FOCAL, zorder=4, edgecolor="white", lw=1.4)
    log_axis(ax, "x", [0.05, 0.1, 0.2, 0.5, 1], (0.048, 1.5))
    names(ax, [KN.get(k, k) for k in order])
    ax.set_ylim(-0.6, len(order) + 0.55)
    top = order[-1]
    for v, s, c, ha in (
        (bk[top]["Spec-PFN"] * 1.09, "Spec-PFN", FOCAL, "right"),
        (best[top], "best classical", DARK, "center"),
        (bk[top]["Plug-in"] * 1.1, "plug-in", COL["Plug-in"], "right"),
    ):
        ax.text(
            v,
            len(order) - 0.42,
            s,
            ha=ha,
            va="bottom",
            fontsize=FS_S,
            color=text_color(c),
            fontweight="semibold" if c == FOCAL else "normal",
        )
    ax.set_xlabel("RMSE, log effective rank")
    header(fig, 0.12, y0 - 0.24, "d", "Error by synthetic family")
    # e: by p/n
    ax = panel(fig, 10.0, y0, 4.2, h)
    bins = syn["by_ratio"]
    mid = np.array([b["ratio"] for b in bins])
    lines = [
        "Plug-in",
        "Nonlinear shrinkage",
        "Richardson extrapolation",
        "Kong-Valiant",
        "Reciprocal extrapolation",
        "Spec-PFN",
    ]
    log_axis(ax, "x", [0.1, 1, 10], (mid[0] / 1.25, mid[-1] * 1.25))
    log_axis(ax, "y", [0.05, 0.1, 0.2, 0.5, 1], (0.04, 1.75))
    for b in lines:
        line(ax, mid, [v[b] for v in bins], b)
    leader_labels(ax, mid[-1], 1.09, [bins[-1][b] for b in lines], lines, gap=0.105)
    ax.set_xlabel(r"units per item, $p/n$")
    ylab(fig, ax, 8.62, "RMSE, log effective rank")
    header(fig, 8.62, y0 - 0.24, "e", r"Gain increases with $p/n$")
    fig.savefig(path, dpi=300)
    return fig


# ======================================== Fig. 3: real representations
def fig3(path):
    fig = plt.figure(figsize=(W, 10.1))
    method_key(
        fig,
        0.10,
        [
            "Spec-PFN",
            "Plug-in",
            "Kong-Valiant",
            "Reciprocal extrapolation",
            "Nonlinear shrinkage",
            "Richardson extrapolation",
        ],
        4,
        others=True,
    )
    x0, w, g, y0, h = 1.42, 5.27, 0.31, 1.62, 2.86
    for i, (pop, t) in enumerate(CURVES):
        x = x0 + i * (w + g)
        ax = panel(fig, x, y0, w, h)
        cu = FD["curves"][pop]["curves"]
        reference(ax, [21, 3900], [np.exp(FD["curves"][pop]["truth"])] * 2)
        for k in [
            "Plug-in",
            "Nonlinear shrinkage",
            "Richardson extrapolation",
            "Reciprocal extrapolation",
            "Kong-Valiant",
            "Spec-PFN",
        ]:
            ns = sorted(cu[k], key=int)
            m, s = np.array([cu[k][n][:2] for n in ns]).T
            ns = np.array(ns, int)
            band(ax, ns, np.exp(m - s), np.exp(m + s), COL[k], a=0.22 if k == "Spec-PFN" else 0.13)
            line(ax, ns, np.exp(m), k)
        log_axis(ax, "x", [25, 100, 400, 1600], (21, 3900))
        log_axis(ax, "y", [20, 50, 100, 200], (14, 370))
        ax.set_xlabel("sample size $n$")
        if i:
            ax.set_yticklabels([])
        else:
            ylab(fig, ax, 0.12, "effective rank")
        header(fig, 0.12 if i == 0 else x, y0 - 0.22, "abc"[i], t)
    # d, e: RMSE by sample size on a shared error axis
    y0, h, w = 6.12, 2.98, 4.12
    for i, (fn, t) in enumerate(((FUN[0], "32 populations, effective rank"), (FUN[1], r"32 populations, $d_{90}$"))):
        x = 1.42 + i * (w + 0.31)
        ax = panel(fig, x, y0, w, h)
        r = FD["real"][fn]["rmse_by_n"]
        ns = np.array([50, 100, 200, 400])
        get = lambda k: np.array([r[k][str(n)] for n in ns])
        ax.fill_between(ns, get(FD["real"][fn]["strongest"]), get("Spec-PFN"), color=mix(FOCAL, 0.14), lw=0, zorder=1)
        for k in BASE:
            if k in HL:
                line(ax, ns, get(k), k)
            elif k in r:
                ax.plot(ns, get(k), color=OTHER, lw=LW_O, zorder=2.5)
        line(ax, ns, get("Spec-PFN"), "Spec-PFN")
        log_axis(ax, "x", ns, (43, 465))
        log_axis(ax, "y", [0.05, 0.1, 0.2, 0.5, 1], (0.032, 1.3))
        ax.set_xlabel("sample size $n$")
        if i:
            ax.set_yticklabels([])
        else:
            ylab(fig, ax, 0.12, "RMSE")
        header(fig, 0.12 if i == 0 else x, y0 - 0.22, "de"[i], t)
    # f: one point per population
    ax = panel(fig, 11.62, y0, 3.62, h, grid=None)
    pr = FD["real"][FUN[0]]["per_population"]
    lo, hi = 0.0165, 0.72
    ax.add_patch(Polygon([(lo, lo), (hi, lo), (hi, hi)], closed=True, fc=mix(FOCAL, 0.10), ec="none", zorder=0))
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=LW_O, ls=(0, (4, 3)), zorder=1)
    for p, v in pr.items():
        c, mk, _ = MOD[FD["populations"][p]["modality"]]
        test = FD["populations"][p]["set"] == "test"
        ax.scatter(
            v["Kong-Valiant"],
            v["Spec-PFN"],
            s=S_B * 1.15,
            marker=mk,
            color=c if test else "white",
            edgecolor="white" if test else c,
            lw=1.1 if test else 2.4,
            zorder=5 if test else 4,
        )
    log_axis(ax, "x", [0.02, 0.05, 0.1, 0.2, 0.5], (lo, hi))
    log_axis(ax, "y", [0.02, 0.05, 0.1, 0.2, 0.5], (lo, hi))
    ax.set_xlabel("RMSE, Kong–Valiant")
    ylab(fig, ax, 10.36, "RMSE, Spec-PFN")
    ax.text(0.97, 0.035, "Spec-PFN better", transform=ax.transAxes, ha="right", va="bottom", fontsize=FS_S, color=FOCAL)
    header(fig, 10.36, y0 - 0.22, "f", "Each population, effective rank")
    hs = [Line2D([], [], marker=mk, ls="", ms=13, color=c, mec="white", label=n) for c, mk, n in MOD.values()]
    hs += [
        Line2D([], [], marker="o", ls="", ms=12, color=MUTED, mec="white", label="test"),
        Line2D([], [], marker="o", ls="", ms=11, mfc="white", mec=MUTED, mew=2.3, label="development"),
    ]
    ax.legend(
        handles=hs,
        loc="center left",
        bbox_to_anchor=(1.03, 0.47),
        frameon=False,
        fontsize=FS_S,
        handlelength=0.9,
        handletextpad=0.35,
        borderaxespad=0,
        borderpad=0,
        labelspacing=0.2,
    )
    fig.savefig(path, dpi=300)
    return fig


# ======================================== Fig. 4: comparisons across layers, networks and sample sizes
def dumbbell(ax, ks, same, diff, ci_same=None, ci_diff=None):
    """ordering accuracy of each estimator: open marker, equal sample sizes; filled marker, different sample sizes."""
    for i, k in enumerate(ks):
        a_, b_, f = same[k], diff[k], k == "Spec-PFN"
        ax.plot([b_, a_], [i, i], color=mix(COL[k], 0.5), lw=4.4 if f else 3.4, zorder=2)
        ax.scatter([a_], [i], s=S_F * 0.85, facecolor="white", edgecolor=COL[k], lw=2.7, zorder=3)
        ax.scatter([b_], [i], s=S_F * 1.1 if f else S_F * 0.95, color=COL[k], edgecolor="white", lw=1.3, zorder=4)
    ax.axvline(50, color=MUTED, lw=LW_R, ls=(0, (4, 3)), zorder=1)
    names(ax, [NAME[k].replace(" ", "\n") for k in ks], linespacing=0.98)
    ax.set_ylim(-0.55, len(ks) - 0.45)
    ax.get_yticklabels()[-1].set(color=FOCAL, fontweight="semibold")
    ax.set_xlim(47, 101)
    ax.set_xticks([50, 60, 70, 80, 90, 100])
    ax.set_xlabel("pairs ordered correctly (%)")


def fig4(path):
    fig = plt.figure(figsize=(W, 11.75))
    CP, LY = FD["comparisons"], FD["layers"]
    KS = [
        "Plug-in",
        "Nonlinear shrinkage",
        "Kong-Valiant",
        "Reciprocal extrapolation",
        "Simulation-based inversion",
        "Spec-PFN",
    ]
    fn = FUN[0]
    y0, h = 0.74, 4.1
    # a: ordering of closely matched pairs of the 32 populations
    ax = panel(fig, 2.5, y0, 3.2, h, grid="x")
    o = [CP[f"ordering|{fn}|{m}|1.05-1.22"]["acc"] for m in ("equal", "different")]
    ks = sorted(KS, key=lambda k: o[1][k])
    dumbbell(ax, ks, *o)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", ms=13, mfc="white", mec=INK, mew=2.5, label="same $n$"),
            Line2D([], [], marker="o", ls="", ms=14, color=INK, mec="white", label="different $n$"),
        ],
        loc="lower right",
        frameon=False,
        handletextpad=0.1,
        borderaxespad=0,
        borderpad=0.1,
        labelspacing=0.3,
        handlelength=1.2,
    )
    header(fig, 0.12, y0 - 0.24, "a", "Closely matched populations")
    # b, c: all layers of all networks, every sample size
    lim = (1.5, 560)
    cols = {n: c for n, c in zip((50, 100, 200, 400), ("#D9A441", "#5E9088", "#3F6E9A", "#1F2F55"))}
    for q, (k, t) in enumerate((("Plug-in", "Plug-in estimate"), ("Spec-PFN", "Spec-PFN"))):
        x = 7.72 + q * 5.1
        ax = panel(fig, x, y0, 4.76, h, grid=None)
        ax.plot(lim, lim, color=TRACK, lw=10, zorder=1)
        ax.plot(lim, lim, color=INK, lw=LW_R, ls=(0, (4, 2.2)), zorder=2)
        for n in (400, 200, 100, 50):
            v = np.array(
                [(z["truth"], z["est"][k][str(n)][0]) for net in LY[fn]["profile"].values() for z in net.values()]
            )
            ax.scatter(*np.exp(v).T, s=78, color=cols[n], edgecolor="white", lw=0.8, zorder=4 if n == 50 else 3)
        log_axis(ax, "x", [2, 5, 10, 20, 50, 100, 200], lim)
        log_axis(ax, "y", [2, 5, 10, 20, 50, 100, 200], lim)
        ax.set_xlabel("population effective rank")
        if q:
            ax.set_yticklabels([])
        else:
            ylab(fig, ax, 6.36, "estimated effective rank")
            leg = ax.legend(
                handles=[
                    Line2D([], [], marker="o", ls="", ms=12, color=cols[n], mec="white", label=f"$n$ = {n}")
                    for n in cols
                ],
                loc="upper left",
                frameon=False,
                handletextpad=0.1,
                borderaxespad=0,
                borderpad=0.1,
                labelspacing=0.25,
                handlelength=1.2,
            )
        header(fig, 6.36 if q == 0 else x, y0 - 0.24, "bc"[q], t + (f", {LY[fn]['layers']} layers" if q == 0 else ""))
    # d: error in each network
    y0, h = 6.58, 3.9
    ax = panel(fig, 2.92, y0, 3.05, h, grid="x")
    A = LY[fn]["rmse"]
    nets = sorted([n for n in A if n != "all"], key=lambda n: A[n]["Plug-in"]) + ["all"]
    best = LY[fn]["strongest"]
    for i, n in enumerate(nets):
        ax.plot([A[n]["Spec-PFN"], A[n]["Plug-in"]], [i, i], color="#CFCBC3", lw=2.4, zorder=1)
        for k in ("Plug-in", best):
            ax.scatter(
                [A[n][k]],
                [i],
                s=S_B * (0.8 if k == best and abs(np.log(A[n][best] / A[n]["Spec-PFN"])) < 0.05 else 1.15),
                color=COL[k],
                marker=MK[k],
                edgecolor="white",
                lw=1.2,
                zorder=3,
            )
        top = abs(np.log(A[n][best] / A[n]["Spec-PFN"])) < 0.05  # nearly equal: the smaller marker lies on top
        ax.scatter([A[n]["Spec-PFN"]], [i], s=S_F, color=FOCAL, edgecolor="white", lw=1.4, zorder=2.5 if top else 4)
    log_axis(ax, "x", [0.05, 0.1, 0.2, 0.5, 1], (0.042, 1.1))
    names(ax, [n if n != "all" else "all layers" for n in nets])
    ax.set_ylim(-0.55, len(nets) + 1.75)
    ax.get_yticklabels()[-1].set(fontweight="semibold")
    ax.set_xlabel("RMSE, log effective rank")
    hs = lambda k: Line2D([], [], marker=MK[k], ls="", color=COL[k], ms=MSIZE[k] + 1, mec="white")
    fig.legend(
        handles=[hs(k) for k in ("Spec-PFN", best, "Plug-in")],
        labels=[NAME[k] for k in ("Spec-PFN", best, "Plug-in")],
        loc="upper left",
        bbox_to_anchor=(0.12 / W, 1 - (y0 - 0.04) / fig.get_figheight()),
        ncol=2,
        frameon=False,
        borderaxespad=0,
        borderpad=0.1,
        columnspacing=0.8,
        handletextpad=0.1,
        handlelength=1.2,
        labelspacing=0.25,
    )
    header(fig, 0.12, y0 - 0.24, "d", "Error by network")
    # e: ordering of closely matched layers
    ax = panel(fig, 9.02, y0, 3.05, h, grid="x")
    o = [LY[fn]["ordering"][f"{m}|1.05-1.22|any"]["acc"] for m in ("equal", "different")]
    ks = sorted(KS, key=lambda k: o[1][k])
    dumbbell(ax, ks, *o)
    header(fig, 6.7, y0 - 0.24, "e", "Closely matched layers")
    # f: differences called from the 90% intervals
    ax = panel(fig, 14.02, y0, 3.8, h)
    fac = [("<1.05", "<1.05"), ("1.05-1.22", "1.05–\n1.22"), ("1.22-1.65", "1.22–\n1.65"), (">1.65", ">1.65")]
    for i, (b, _) in enumerate(fac):
        c = CP[f"calls|{fn}|different|{b}"]
        ok = c["called"] * c["correct"] / 100
        ax.bar(i, ok, 0.62, color=FOCAL, zorder=3)
        ax.bar(i, c["called"] - ok, 0.62, bottom=ok, color="#8A909B", zorder=3)
    ax.set_xticks(range(4))
    ax.set_xticklabels([l for _, l in fac])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 101)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("ratio of population values")
    ylab(fig, ax, 12.74, "pairs called different (%)")
    ax.legend(
        handles=[Patch(fc=FOCAL, label="right order"), Patch(fc="#8A909B", label="wrong order")],
        loc="upper left",
        frameon=False,
        handlelength=1.0,
        handletextpad=0.45,
        borderaxespad=0,
        borderpad=0.1,
        labelspacing=0.25,
    )
    header(fig, 12.74, y0 - 0.24, "f", "Pairs called different")
    fig.savefig(path, dpi=300)
    return fig


# ======================================== Fig. 5: efficiency, calibration, components
COMPONENTS = [
    "reference model",
    "all generator-based examples",
    "closed-form populations only",
    "no anchor",
    "no classical estimators",
    "no Kong-Valiant",
    "no subsampling curve",
    "no marginal statistics",
    "no quantiles and shares",
    "MLP in place of the trees",
]
FAMILY = {"convolutional features": "convolutional", "ReLU features": "ReLU"}


def fig5(path):
    fig = plt.figure(figsize=(W, 10.1))
    PALE, STEEL = mix(FOCAL, 0.5), "#8A909B"
    y0, h = 0.74, 3.3
    # a: sample size needed by each classical estimator
    ax = panel(fig, 2.12, y0, 3.55, h, grid="x")
    SE = FD["sample_efficiency"]
    get = lambda k, j: np.array([SE[p]["100"][k][j] for p in SE if "100" in SE[p]])
    ks = sorted(
        ["Plug-in", "Nonlinear shrinkage", "Kong-Valiant", "Richardson extrapolation", "Reciprocal extrapolation"],
        key=lambda k: np.median(get(k, 0)),
    )
    ax.axvline(1, color=FOCAL, lw=2.2, ls=(0, (4, 3)), zorder=1)
    for i, k in enumerate(ks):
        v, c = get(k, 0) / 100, get(k, 1).astype(bool)
        o = np.argsort(v)
        yy = np.zeros(len(v))
        lv = np.log10(v)  # vertical offsets that keep neighbouring points apart
        for a_, j in enumerate(o):
            for off in (0, 0.13, -0.13, 0.26, -0.26, 0.39, -0.39):
                if all(np.hypot((lv[j] - lv[q]) / 0.052, (off - yy[q]) / 0.125) >= 1 for q in o[:a_]):
                    yy[j] = off
                    break
            else:
                yy[j] = 0.39 * (-1) ** a_
        ax.scatter(v[~c], i + yy[~c], s=80, color=COL[k], edgecolor="white", lw=0.8, zorder=3)
        for val in np.unique(v[c]):  # not reached: stacked at the largest evaluated size
            j = np.flatnonzero(c & (v == val))
            st = min(0.13, 0.84 / max(len(j) - 1, 1))
            yy[j] = (np.arange(len(j)) - (len(j) - 1) / 2) * st
        ax.scatter(v[c], i + yy[c], s=66, facecolor="white", edgecolor=COL[k], lw=2.0, zorder=3)
        med = np.median(v)
        ax.plot(
            [med, med],
            [i - 0.42, i + 0.42],
            color=INK,
            lw=4,
            zorder=5,
            solid_capstyle="round",
            path_effects=[pe.Stroke(linewidth=6.5, foreground="white"), pe.Normal()],
        )
        ax.text(
            1.05,
            i,
            f"{med:.1f}×",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=FS_L,
            color=INK,
            fontweight="semibold",
        )
    ax.text(
        1.05,
        len(ks) - 0.47,
        "median",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=FS_S,
        color=MUTED,
    )
    log_axis(ax, "x", [0.3, 1, 3, 10, 30], (0.2, 42))
    names(ax, [NAME[k].replace(" ", "\n") for k in ks], linespacing=1.02)
    ax.set_ylim(-0.55, len(ks) - 0.3)
    ax.set_xlabel("items needed / 100")
    header(fig, 0.12, y0 - 0.24, "a", "Items to match Spec-PFN")
    # b: interval coverage on the test populations
    ax = panel(fig, 8.0, y0, 3.75, h, grid="both")
    cov = FD["coverage"]
    lv = np.array([0.5, 0.68, 0.8, 0.9, 0.95])
    ax.plot([35, 100], [35, 100], color=MUTED, lw=LW_R, ls=(0, (4, 3)), zorder=2)
    for fn, mk in ((FUN[0], "o"), (FUN[1], "s")):
        for y, c, z, lw in (
            ([cov[fn]["synthetic"][str(l)]["test"] for l in lv], STEEL, 3, 3.0),
            ([cov[fn]["dev"][str(l)]["coverage"] for l in lv], FOCAL, 5, LW_F),
        ):
            y = 100 * np.array(y)
            ax.plot(100 * lv, y, color="white", lw=lw + 1.8, zorder=z)
            ax.plot(100 * lv, y, color=c, lw=lw, zorder=z + 0.1)
            ax.plot(
                100 * lv,
                y,
                color=c,
                lw=0,
                marker=mk,
                ms=13 if mk == "o" else 11.5,
                mec="white",
                mew=1.2,
                zorder=z + 0.2,
                clip_on=False,
            )
    ax.set_xlim(45, 100)
    ax.set_ylim(30, 101.5)
    ax.set_xticks([50, 60, 70, 80, 90, 100])
    ax.set_yticks([40, 60, 80, 100])
    ax.set_xlabel("nominal coverage (%)")
    ylab(fig, ax, 6.86, "coverage (%)")
    ax.add_artist(
        ax.legend(
            handles=[
                Line2D([], [], color=FOCAL, lw=LW_F, label="real data"),
                Line2D([], [], color=STEEL, lw=3.4, label="synthetic data"),
            ],
            title="calibrated on",
            title_fontsize=FS_S,
            alignment="left",
            loc="lower right",
            frameon=False,
            handlelength=1.1,
            handletextpad=0.45,
            borderaxespad=0,
            borderpad=0.1,
            labelspacing=0.3,
        )
    )
    ax.legend(
        handles=[
            Line2D([], [], color=MUTED, lw=0, marker="o", ms=12, label="effective rank"),
            Line2D([], [], color=MUTED, lw=0, marker="s", ms=11, label="$d_{90}$"),
        ],
        loc="upper left",
        frameon=False,
        handletextpad=0.1,
        borderaxespad=0,
        borderpad=0.1,
        labelspacing=0.3,
        handlelength=1.2,
    )
    header(fig, 6.86, y0 - 0.24, "b", "Coverage, test populations")
    # c: the two correction models and their average
    ax = panel(fig, 13.52, y0, 4.33, h)
    M = FD["models"]
    gx = [0, 1, 2.35, 3.35]
    groups = [(FUN[0], "dev"), (FUN[0], "test"), (FUN[1], "dev"), (FUN[1], "test")]
    mem = [
        ("Spec-PFN (closed-form model)", "#A9ADB4", "closed-form prior"),
        ("Spec-PFN (mixed-prior model)", mix(FOCAL, 0.48), "mixed prior"),
        ("Spec-PFN", FOCAL, "average"),
    ]
    for x, (fn, st) in zip(gx, groups):
        for j, (k, c, _) in enumerate(mem):
            ax.bar(x + (j - 1) * 0.27, M[fn][k][st], 0.245, color=c, zorder=3)
    ax.set_xticks(gx)
    ax.set_xticklabels(["dev.", "test", "dev.", "test"])
    ax.set_xlim(-0.5, 3.85)
    ax.set_ylim(0, 0.172)
    ax.set_yticks([0, 0.05, 0.1, 0.15])
    ax.set_yticklabels(["0", "0.05", "0.10", "0.15"])
    ax.tick_params(axis="x", length=0)
    for a_, b_, s in ((0, 1, "effective rank"), (2.35, 3.35, "$d_{90}$")):
        ax.plot(
            [a_ - 0.4, b_ + 0.4],
            [-0.175, -0.175],
            transform=ax.get_xaxis_transform(),
            color=MUTED,
            lw=1.5,
            clip_on=False,
        )
        ax.text(
            (a_ + b_) / 2,
            -0.205,
            s,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=FS_L,
            color=INK,
        )
    ylab(fig, ax, 12.24, "RMSE")
    ax.legend(
        handles=[Patch(fc=c, label=l) for _, c, l in mem],
        loc="upper left",
        frameon=False,
        handlelength=1.0,
        handletextpad=0.45,
        borderaxespad=0,
        borderpad=0.1,
        labelspacing=0.25,
    )
    header(fig, 12.24, y0 - 0.24, "c", "Two models averaged")
    # d: one component removed or changed (band, five models trained on random subsets)
    y0, h = 5.68, 3.42
    ax = panel(fig, 4.12, y0, 2.95, h, grid="x")
    AR, sr = FD["components"][FUN[0]], FD["training_size"]["subsets"]
    ref = AR["reference model"]["all"]
    keep = sorted(COMPONENTS, key=lambda k: AR[k]["all"])
    ax.axvspan(min(sr), max(sr), color=mix(FOCAL, 0.13), lw=0, zorder=0.5)
    ax.axvline(ref, color=FOCAL, lw=1.9, ls=(0, (4, 3)), zorder=1)
    for i, k in enumerate(keep):
        v = AR[k]["all"]
        f = k == "reference model"
        ax.plot([ref, v], [i, i], color=mix(FOCAL, 0.4), lw=3.4, zorder=2)
        ax.scatter(
            [v], [i], s=S_F if f else S_B, color=FOCAL if f else mix(FOCAL, 0.66), edgecolor="white", lw=1.3, zorder=3
        )
    names(ax, [k.replace("Kong-V", "Kong–V").replace("of the trees", "of trees") for k in keep])
    ax.set_ylim(-0.6, len(keep) - 0.4)
    ax.get_yticklabels()[keep.index("reference model")].set(color=FOCAL, fontweight="semibold")
    ax.set_xlim(0.079, 0.113)
    ax.set_xticks([0.08, 0.09, 0.10, 0.11])
    ax.set_xlabel("RMSE, log effective rank")
    header(fig, 0.12, y0 - 0.24, "d", "One component removed or changed")
    # e: family group held out of the prior
    ax = panel(fig, 9.5, y0 + 0.36, 3.25, h - 0.36, grid="x")
    LK = FD["held_out"][FUN[0]]
    ks = sorted(LK, key=lambda k: LK[k]["best_classical"])
    DARK = "#33363E"
    for i, k in enumerate(ks):
        v = LK[k]
        ax.plot([v["in_prior"], max(v["held_out"], v["best_classical"])], [i, i], color="#CFCBC3", lw=2.6, zorder=1)
        ax.scatter([v["in_prior"]], [i], s=S_F * 0.85, color=FOCAL, edgecolor="white", lw=1.3, zorder=3)
        ax.scatter(
            [v["best_classical"]], [i], s=S_B * 0.95, marker="d", color=DARK, edgecolor="white", lw=1.0, zorder=5
        )
        ax.scatter([v["held_out"]], [i], s=S_F * 0.95, facecolor="none", edgecolor=FOCAL, lw=2.6, zorder=4)
    log_axis(ax, "x", [0.05, 0.1, 0.2, 0.4], (0.054, 0.4))
    names(ax, [FAMILY.get(k, k) for k in ks])
    ax.set_ylim(-0.6, len(ks) - 0.4)
    ax.set_xlabel("RMSE, log effective rank")
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", ms=14, color=FOCAL, mec="white", label="in prior"),
            Line2D([], [], marker="o", ls="", ms=12.5, mfc="none", mec=FOCAL, mew=2.5, label="held out"),
            Line2D([], [], marker="d", ls="", ms=12.5, color=DARK, mec="white", label="best classical"),
        ],
        loc="lower right",
        bbox_to_anchor=(1.03, 1.0),
        ncol=3,
        frameon=False,
        borderaxespad=0,
        borderpad=0.1,
        columnspacing=1.0,
        handletextpad=0.1,
        handlelength=1.2,
    )
    header(fig, 7.52, y0 - 0.24, "e", "Family group held out")
    # f: number of training examples
    ax = panel(fig, 14.42, y0, 3.43, h)
    SZ = FD["training_size"]
    n_ = SZ["examples"].index(16000) + 1
    m = np.array(SZ["examples"][:n_], float)
    for ky, c, lw in (("synthetic", STEEL, 3.4), ("real", FOCAL, LW_F)):
        yv, sd = np.array(SZ[ky][:n_]), np.array(SZ[ky + "_sd"][:n_])
        band(ax, m, yv - sd, yv + sd, c, a=0.20)
        ax.plot(
            m,
            yv,
            color=c,
            lw=0,
            marker="o" if ky == "real" else "s",
            ms=MS_F if ky == "real" else 11,
            mec="white",
            mew=1.3,
            zorder=5,
        )
        ax.plot(m, yv, color=c, lw=lw, zorder=4)
    log_axis(ax, "x", [1000, 2000, 4000, 8000, 16000], (880, 18200))
    ax.set_ylim(0.079, 0.134)
    ax.set_yticks([0.08, 0.09, 0.10, 0.11, 0.12, 0.13])
    ax.set_yticklabels(["0.08", "0.09", "0.10", "0.11", "0.12", "0.13"])
    ax.text(6300, 0.1165, "synthetic", color=text_color(STEEL), fontsize=FS_S, ha="left", va="center")
    ax.text(1000, 0.0868, "real", color=FOCAL, fontsize=FS_S, ha="left", va="center", fontweight="semibold")
    ax.set_xlabel("training examples")
    ylab(fig, ax, 13.14, "RMSE, log effective rank")
    header(fig, 13.14, y0 - 0.24, "f", "Training-set size")
    fig.savefig(path, dpi=300)
    return fig


# ======================================== Fig. 6: applications
def fig6(path):
    fig = plt.figure(figsize=(W, 11.0))
    method_key(
        fig,
        0.12,
        [
            "Spec-PFN",
            "Plug-in",
            "Kong-Valiant",
            "Reciprocal extrapolation",
            "Nonlinear shrinkage",
            "Richardson extrapolation",
        ],
        4,
        others=True,
    )
    y0, h = 1.78, 3.05
    # a: depth profile of single classes
    ax = panel(fig, 1.42, y0, 4.75, h)
    Q = list(FD["classes"][FUN[0]]["points"].values())
    x = np.arange(9)
    by = lambda g: np.exp(np.array([[g(z) for z in Q if z["depth"] == l] for l in x]))
    gm = lambda v: np.exp(np.log(v).mean(1))
    reference(ax, x, gm(by(lambda z: z["truth"])))
    for k in ("Plug-in", "Kong-Valiant", "Spec-PFN"):
        v = by(lambda z: z["est"][k]["50"][0])
        band(ax, x, v.min(1), v.max(1), COL[k], a=0.22 if k == "Spec-PFN" else 0.15)
        line(ax, x, gm(v), k)
    ax.plot(
        x,
        gm(by(lambda z: z["truth"])),
        color=INK,
        lw=1.9,
        ls=(0, (3, 2.4)),
        zorder=9,
        path_effects=[pe.Stroke(linewidth=3.8, foreground="white"), pe.Normal()],
    )
    log_axis(ax, "y", [5, 10, 20, 50, 100, 200], (3.2, 210))
    ax.set_xlim(-0.35, 8.35)
    ax.set_xticks(x)
    ax.set_xticklabels(["stem"] + [f"{i // 2 + 1}.{i % 2 + 1}" for i in range(8)])
    ax.set_xlabel("ResNet-18 block")
    ylab(fig, ax, 0.12, "effective rank")
    header(fig, 0.12, y0 - 0.22, "a", "Single classes, 50 images")
    # b: training dynamics
    ax = panel(fig, 7.62, y0, 4.15, h)
    Y = FD["dynamics"]
    st, r = np.array(Y["steps"]), Y["layer 1"]
    reference(ax, st, np.exp(r["truth"]))
    for k in ("Plug-in", "Kong-Valiant", "Spec-PFN"):
        a = np.array(r["estimates"][k])
        m, s = a.mean(1), a.std(1)
        band(ax, st, np.exp(m - s), np.exp(m + s), COL[k], a=0.22 if k == "Spec-PFN" else 0.15)
        line(ax, st, np.exp(m), k)
    log_axis(ax, "x", [1, 10, 100, 1000, 10000], (0.8, 10500))
    log_axis(ax, "y", [5, 10, 20, 50], (6, 56))
    ax.set_xlabel("training step")
    ylab(fig, ax, 6.52, "effective rank")
    header(fig, 6.52, y0 - 0.22, "b", "Training dynamics, hidden layer 1")
    # c: error over the 20 network states
    ax = panel(fig, 13.62, y0, 4.23, h)
    ns = np.array([50, 100, 200])
    for k in ("Ledoit-Wolf", "OAS", "Cross-validated PCA", "Half-sample jackknife"):
        ax.plot(ns, [Y["rmse"][k][str(n)] for n in ns], color=OTHER, lw=LW_O, zorder=2.5)
    for k in (
        "Plug-in",
        "Kong-Valiant",
        "Nonlinear shrinkage",
        "Richardson extrapolation",
        "Reciprocal extrapolation",
        "Spec-PFN",
    ):
        line(ax, ns, [Y["rmse"][k][str(n)] for n in ns], k)
    log_axis(ax, "x", ns, (44, 227))
    log_axis(ax, "y", [0.05, 0.1, 0.2, 0.5], (0.046, 0.76))
    ax.set_xlabel("sample size $n$")
    ylab(fig, ax, 12.34, "RMSE")
    header(fig, 12.34, y0 - 0.22, "c", "Error over 20 network states")
    # d: Vendi score against sample size
    y0, h = 6.44, 3.55
    ax = panel(fig, 1.42, y0, 3.95, h)
    V = FD["vendi"]
    sets = V["sets"]
    nsv = [25, 50, 100, 200, 400]
    pick = {}
    for s in sets:
        pick.setdefault(len(s.split("-")), s)
    est = lambda s, k, n: np.exp(sets[s]["estimates"][k][str(n)])
    for c_, t in ((1, 0.55), (4, 0.78), (10, 1.0)):
        s = pick[c_]
        tr = np.exp(sets[s]["truth"])
        reference(ax, [21, 480], [tr, tr])
        line(ax, nsv, [est(s, "Plug-in", n) for n in nsv], "Plug-in", color=mix(COL["Plug-in"], t))
        line(ax, nsv, [est(s, "Spec-PFN", n) for n in nsv], "Spec-PFN", color=mix(FOCAL, t))
        ax.text(
            1.03,
            tr,
            f"{c_} class" + ("es" if c_ > 1 else ""),
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=FS_S,
            color=INK,
        )
    log_axis(ax, "x", nsv, (21, 480))
    log_axis(ax, "y", [10, 20, 50], (9, 86))
    ax.set_xlabel("sample size $n$")
    ylab(fig, ax, 0.12, "Vendi score")
    header(fig, 0.12, y0 - 0.22, "d", "Diversity of three image sets")
    # e: estimate from 50 images against the population value
    ax = panel(fig, 8.0, y0, 3.5, h, grid=None)
    T = np.exp([v["truth"] for v in sets.values()])
    ax.plot([9, 86], [9, 86], color=TRACK, lw=10, zorder=1)
    ax.plot([9, 86], [9, 86], color=INK, lw=LW_R, ls=(0, (4, 2.2)), zorder=2)
    ax.scatter(
        T,
        [est(s, "Plug-in", 50) for s in sets],
        s=S_B,
        marker=MK["Plug-in"],
        color=COL["Plug-in"],
        edgecolor="white",
        lw=1.1,
        zorder=3,
    )
    ax.scatter(
        T, [est(s, "Spec-PFN", 50) for s in sets], s=S_F * 0.85, color=FOCAL, edgecolor="white", lw=1.2, zorder=4
    )
    log_axis(ax, "x", [30, 40, 50, 60, 70], (26, 77))
    log_axis(ax, "y", [10, 20, 50], (11.5, 86))
    ax.set_xlabel("population Vendi score")
    ylab(fig, ax, 6.98, "estimate, $n = 50$")
    header(fig, 6.98, y0 - 0.22, "e", f"All {len(sets)} image sets")
    # f: pairwise ordering (open, both sets with the same n; filled, different n)
    ax = panel(fig, 13.92, y0, 3.8, h, grid="x")
    ks = ["Plug-in", "Kong-Valiant", "Reciprocal extrapolation", "Nonlinear shrinkage", "Ledoit-Wolf", "Spec-PFN"]
    for i, k in enumerate(ks):
        a_, b_ = V["ordered"]["equal"][k] * 100, V["ordered"]["different"][k] * 100
        f = k == "Spec-PFN"
        ax.plot([b_, a_], [i, i], color=mix(COL[k], 0.5), lw=4.4 if f else 3.4, zorder=2)
        ax.scatter([a_], [i], s=S_F * 0.85, facecolor="white", edgecolor=COL[k], lw=2.7, zorder=3)
        ax.scatter([b_], [i], s=S_F * 1.1 if f else S_F * 0.95, color=COL[k], edgecolor="white", lw=1.3, zorder=4)
    names(ax, [NAME[k].replace(" ", "\n") for k in ks], linespacing=0.98)
    ax.set_ylim(-0.55, len(ks) - 0.45)
    ax.get_yticklabels()[-1].set(color=FOCAL, fontweight="semibold")
    ax.set_xlim(49, 101)
    ax.set_xticks([50, 60, 70, 80, 90, 100])
    ax.set_xlabel("pairs ordered correctly (%)")
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", ms=13, mfc="white", mec=INK, mew=2.5, label="same $n$"),
            Line2D([], [], marker="o", ls="", ms=14, color=INK, mec="white", label="different $n$"),
        ],
        loc="upper left",
        frameon=False,
        handletextpad=0.1,
        borderaxespad=0,
        borderpad=0.1,
        labelspacing=0.3,
        handlelength=1.2,
    )
    header(fig, 11.92, y0 - 0.22, "f", "Ordering sets by diversity")
    fig.savefig(path, dpi=300)
    return fig


if __name__ == "__main__":
    out = os.environ.get("SPEC_FIG", "figures")
    os.makedirs(out, exist_ok=True)
    for f, n in (
        (fig2, "Fig2_synthetic_phase_SpecPFN"),
        (fig3, "Fig3_real_populations_SpecPFN"),
        (fig4, "Fig4_comparisons_SpecPFN"),
        (fig5, "Fig5_efficiency_calibration_ablation_SpecPFN"),
        (fig6, "Fig6_applications_SpecPFN"),
    ):
        plt.close(f(os.path.join(out, n + ".png")))

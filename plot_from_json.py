"""Result figures (Fig. 2-5) regenerated from results/figure_data.json only."""
import json, numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import os
from matplotlib import patheffects as pe
from matplotlib.patches import Polygon
# type scale for an 18 in canvas printed at 183 mm (x0.4): titles 8.4 pt, axis labels 8 pt, ticks / keys / notes 7.4 pt
FS_T, FS_L, FS_S, FS_LET = 21, 20, 18.5, 26
LW_F, LW_B, LW_O, LW_R = 4.2, 2.6, 1.8, 2.0        # focal, named baseline, other baseline, reference line
MS_F, MS_B, MS_O = 11, 7, 5
S_F, S_B = 220, 150                                 # scatter areas: focal, other
plt.rcParams.update({"font.size": FS_L, "axes.labelsize": FS_L, "axes.titlesize": FS_T, "xtick.labelsize": FS_S, "ytick.labelsize": FS_S,
                     "legend.fontsize": FS_S, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round"})
plt.rcParams.update({"font.family": "Inter", "mathtext.fontset": "custom", "mathtext.rm": "Inter", "mathtext.it": "Inter:italic",
                     "mathtext.bf": "Inter:bold", "savefig.facecolor": "white", "figure.facecolor": "white"})
FD = json.load(open(os.environ.get("SPEC_FD", "results/figure_data.json")))
FUN = ["log effective rank", "log d90"]
INK, MUTED, GRID = "#0F172A", "#64748B", "#E2E8F0"
FOCAL = "#6D28D9"
COL = {"Spec-PFN": FOCAL, "Plug-in": "#E59A2F", "Ledoit-Wolf": "#93B5D6", "OAS": "#B4C6D6",
       "Nonlinear shrinkage": "#2C8C80", "Cross-validated PCA": "#C9A27F", "Half-sample jackknife": "#AFC08B",
       "Richardson extrapolation": "#8098AD", "Kong-Valiant": "#3B78BD", "Bootstrap bias correction": "#D69AB0",
       "Simulation-based inversion": "#57534E"}
OTHER = "#D4D4D8"                                    # estimators not named in a figure's key
HL = ["Kong-Valiant", "Richardson extrapolation", "Nonlinear shrinkage", "Plug-in", "Simulation-based inversion"]
NAME = {"Spec-PFN": "Spec-PFN", "Plug-in": "plug-in", "Ledoit-Wolf": "Ledoit–Wolf", "OAS": "OAS", "Analytical NLS": "nonlinear shrinkage",
        "Nonlinear shrinkage": "nonlinear shrinkage", "Cross-validated PCA": "CV-PCA", "Half-sample jackknife": "half-sample jackknife",
        "Richardson extrapolation": "Richardson extrapolation", "Kong-Valiant": "Kong–Valiant", "Bootstrap bias correction": "bootstrap bias correction",
        "Simulation-based inversion": "simulation-based inversion"}
BASE = [k for k in COL if k != "Spec-PFN"]
COL["Analytical NLS"] = COL["Nonlinear shrinkage"]          # bank re-implementation (applications)
MOD_COL = {"images: pixels": "#64748B", "random features": "#0EA5E9", "trained network layers": "#F97316", "tabular": "#A16207",
           "word embeddings": "#0D9488", "pretrained vision network": "#DB2777", "pretrained language model": "#CA8A04"}
MOD_MK = {"images: pixels": "s", "random features": "D", "trained network layers": "o", "tabular": "P", "word embeddings": "^",
          "pretrained vision network": "h", "pretrained language model": "v"}
MOD_NAME = {"images: pixels": "image pixels", "random features": "random features", "trained network layers": "trained MLP layers",
            "tabular": "tabular", "word embeddings": "word embeddings", "pretrained vision network": "ResNet-18 (ImageNet)",
            "pretrained language model": "MiniLM sentences"}

SHORT = {"mnist pixels (300 random pixels)": "MNIST pixels", "fashion pixels (300 random pixels)": "Fashion pixels",
         "mnist random-ReLU features": "MNIST rand. ReLU", "fashion random-ReLU features": "Fashion rand. ReLU",
         "mnist trained MLP hidden layer": "MNIST MLP", "fashion trained MLP hidden layer": "Fashion MLP",
         "mnist 2-layer MLP, 2nd hidden layer": "MNIST MLP (2nd layer)", "fashion 2-layer MLP, 2nd hidden layer": "Fashion MLP (2nd layer)",
         "mnist random-CNN features": "MNIST rand. CNN", "fashion random-CNN features": "Fashion rand. CNN",
         "covtype standardised features": "covtype (standardised)", "covtype trained MLP hidden layer": "covtype MLP",
         "covtype random-ReLU features": "covtype rand. ReLU", "letter trained MLP hidden layer": "letter MLP",
         "letter random-ReLU features": "letter rand. ReLU", "GloVe-50 word vectors": "GloVe-50", "GloVe-100 word vectors": "GloVe-100",
         "GloVe-200 word vectors": "GloVe-200", "GloVe-Twitter-50 word vectors": "GloVe-Twitter-50", "GloVe-Twitter-100 word vectors": "GloVe-Twitter-100",
         "Gutenberg PPMI-SVD word vectors": "PPMI-SVD", "GloVe-300 word vectors": "GloVe-300", "GloVe-Twitter-200 word vectors": "GloVe-Twitter-200",
         "word2vec GoogleNews-300 vectors": "word2vec", "fastText wiki-news-300 vectors": "fastText",
         "ResNet-18 (ImageNet) CIFAR-10 layer1.1 output": "ResNet block 1", "ResNet-18 (ImageNet) CIFAR-10 layer2.1 output": "ResNet block 2",
         "ResNet-18 (ImageNet) CIFAR-10 layer3.1 output": "ResNet block 3", "ResNet-18 (ImageNet) CIFAR-10 layer4.1 output": "ResNet block 4",
         "MiniLM-L6 sentence embeddings, Gutenberg sentences": "MiniLM Gutenberg", "MiniLM-L6 sentence embeddings, Shakespeare lines": "MiniLM Shakespeare",
         "MiniLM-L6 sentence embeddings, AG News articles": "MiniLM AG News"}


def mix(c, t, w="white"):
    c, w = np.array(to_rgb(c)), np.array(to_rgb(w))
    return tuple(w + (c - w) * t)


def style(ax, grid="y"):
    """open frame: left and bottom spines only, set slightly outward; hairline grid."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#475569"); ax.spines[s].set_linewidth(1.4); ax.spines[s].set_position(("outward", 6))
    ax.tick_params(colors="#475569", labelcolor="#334155", width=1.4, length=6)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.9, zorder=0)
        ax.set_axisbelow(True)


def letter(ax, s, dx=-0.13, dy=1.06):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=FS_LET, fontweight="bold", va="bottom", ha="left", color=INK)


def glow(artist, color=None, lw=LW_F):
    """soft halo under the focal series."""
    color = color or FOCAL
    artist.set_path_effects([pe.Stroke(linewidth=lw + 8, foreground=color, alpha=0.13), pe.Stroke(linewidth=lw + 3.5, foreground=color, alpha=0.18), pe.Normal()])
    return artist


def shadow(coll):
    """soft drop shadow under scatter markers."""
    coll.set_path_effects([pe.SimplePatchShadow(offset=(1.6, -1.6), shadow_rgbFace=INK, alpha=0.16), pe.Normal()])
    return coll


def halo(txt, w=5):
    txt.set_path_effects([pe.withStroke(linewidth=w, foreground="white")])
    return txt


def gradient_region(ax, verts, color, a0=0.30, a1=0.03, direction="v", z=1):
    """fill a data-space polygon with a colour gradient (strong at the top, or at the left for direction='h')."""
    from matplotlib.colors import to_rgba
    r, g, b, _ = to_rgba(color)
    t = np.linspace(a0, a1, 256)
    img = np.zeros((256, 1, 4)) if direction == "v" else np.zeros((1, 256, 4))
    img[..., 0], img[..., 1], img[..., 2] = r, g, b
    img[..., 3] = t[:, None] if direction == "v" else t[None, :]
    im = ax.imshow(img, extent=(0, 1, 0, 1), transform=ax.transAxes, aspect="auto", zorder=z, interpolation="bicubic")
    poly = Polygon(verts, closed=True, transform=ax.transData, fc="none", ec="none")
    ax.add_patch(poly)
    im.set_clip_path(poly)
    return im


def gradient_bar(ax, x, h, w, color, bottom=0.0, horizontal=False, z=3):
    """bar with a vertical (or horizontal) light-to-saturated gradient and a thin saturated cap."""
    cm = LinearSegmentedColormap.from_list("g", [mix(color, 0.30), mix(color, 1.0)])
    if horizontal:
        ax.imshow(np.linspace(0, 1, 100)[None, :], extent=(bottom, bottom + h, x - w / 2, x + w / 2), aspect="auto", cmap=cm, zorder=z)
        ax.plot([bottom + h, bottom + h], [x - w / 2, x + w / 2], color=color, lw=3, zorder=z + 0.1, solid_capstyle="butt")
    else:
        ax.imshow(np.linspace(1, 0, 100)[:, None], extent=(x - w / 2, x + w / 2, bottom, bottom + h), aspect="auto", cmap=cm, zorder=z)
        ax.plot([x - w / 2, x + w / 2], [bottom + h, bottom + h], color=color, lw=3, zorder=z + 0.1, solid_capstyle="butt")


def end_labels(ax, x, ys, labels, colors, gap=0.075, log=True, bold=(), fs=FS_S):
    """direct labels at the right end of lines, pushed apart (in log10 units when log=True) so that none overlap."""
    t = np.log10(ys) if log else np.array(ys, float)
    o = np.argsort(t)
    pos = t[o].copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    shift = (pos - t[o]).mean() * 0.5
    pos -= shift
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    for k, i in enumerate(o):
        y = 10 ** pos[k] if log else pos[k]
        ax.text(x, y, labels[i], color=colors[i], fontsize=fs, va="center", ha="left",
                fontweight="semibold" if labels[i] in bold else "normal")


def fmt_num(v):
    if v >= 1000:
        return f"{v / 1000:g}k"
    return f"{v:g}"


def nice_log(ax, axis="y", subs=(1, 2, 5), lo=None, hi=None):
    """major ticks at subs x 10^k inside the current limits, plain-number labels, no minor labels."""
    from matplotlib.ticker import NullFormatter, FixedLocator
    a, b = (ax.get_ylim() if axis == "y" else ax.get_xlim())
    a, b = (lo or a), (hi or b)
    ticks = [s_ * 10.0 ** e for e in range(int(np.floor(np.log10(a))) - 1, int(np.ceil(np.log10(b))) + 1) for s_ in subs]
    ticks = [t for t in ticks if a <= t <= b]
    if len(ticks) > 6:
        ticks = ticks[::2]
    tgt = ax.yaxis if axis == "y" else ax.xaxis
    tgt.set_major_locator(FixedLocator(ticks))
    tgt.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt_num(v)))
    tgt.set_minor_formatter(NullFormatter())


def band(ax, x, lo, hi, color, a=0.18):
    ax.fill_between(x, lo, hi, color=color, alpha=a, lw=0, zorder=2)


# ======================================================================================= Fig. 2: synthetic
def fig2(path):
    ph, syn = FD["phase"], FD["synthetic"]
    fig = plt.figure(figsize=(18, 9.6))
    gs = fig.add_gridspec(2, 7, width_ratios=[1, 1, 1, 1, 1, 1, 0.11], height_ratios=[1, 1.0], hspace=0.46, wspace=0.62,
                          left=0.065, right=0.955, top=0.93, bottom=0.085)
    ns = np.array(ph["ns"]); pn = ph["p"] / ns; al = np.array(ph["alphas"])
    xe = np.exp(np.r_[np.log(pn[0]) + (np.log(pn[0]) - np.log(pn[1])) / 2, (np.log(pn[:-1]) + np.log(pn[1:])) / 2, np.log(pn[-1]) - (np.log(pn[-2]) - np.log(pn[-1])) / 2])
    ye = np.r_[al[0] - 0.1, (al[:-1] + al[1:]) / 2, al[-1] + 0.1]
    cm = LinearSegmentedColormap.from_list("div", ["#1E3A8A", "#3B82F6", "#BFDBFE", "#FFFFFF", "#FECACA", "#EF4444", "#7F1D1D"])
    vmax = 1.2
    keys = ["Plug-in", ph["best_classical"], "Spec-PFN"]
    titles = ["Plug-in estimate", {"Ledoit-Wolf": "Ledoit–Wolf shrinkage", "Analytical NLS": "Nonlinear shrinkage"}.get(ph["best_classical"], NAME[ph["best_classical"]]), "Spec-PFN"]
    for i, (k, t) in enumerate(zip(keys, titles)):
        ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
        B = np.array(ph["bias"][k])
        m = ax.pcolormesh(xe, ye, B, cmap=cm, vmin=-vmax, vmax=vmax, shading="flat", rasterized=True, edgecolors="white", linewidth=0.7)
        ax.set_xscale("log")
        ax.set_xticks([0.3, 1, 3, 10]); ax.set_xticklabels(["0.3", "1", "3", "10"])
        ax.set_xlim(xe.max(), xe.min()) if False else ax.set_xlim(xe.min(), xe.max())
        ax.set_xlabel(r"units per sample, $p/n$")
        if i == 0:
            ax.set_ylabel(r"spectral decay $a$  ($\lambda_i \propto i^{-a}$)")
        else:
            ax.set_yticklabels([])
        ax.set_title(t, loc="left", fontsize=FS_T, color=INK, pad=10)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors="#334155", width=1.3, length=5)
        rm = ph["rmse"][k]
        halo(ax.text(0.03, 0.96, f"RMSE {rm:.3f}", transform=ax.transAxes, ha="left", va="top", fontsize=FS_L, color=INK, fontweight="semibold"), w=5)
        letter(ax, "abc"[i], dx=-0.2 if i == 0 else -0.08)
    cax = fig.add_subplot(gs[0, 6])
    cb = fig.colorbar(m, cax=cax, extend="both")
    cb.set_ticks([-1.2, -0.6, 0, 0.6, 1.2])
    cb.set_ticklabels(["−1.2", "−0.6", "0", "0.6", "1.2"])
    cb.set_label("bias of log effective rank", fontsize=FS_L)
    cb.outline.set_visible(False)
    cax.tick_params(labelsize=FS_S)
    # d: by population kind
    ax = fig.add_subplot(gs[1, 0:4])
    style(ax, grid="y")
    bk = syn[FUN[0]]["by_kind"]
    order = sorted(bk, key=lambda k: -min(bk[k][b] for b in COL if b in bk[k] and b != "Spec-PFN"))
    KN = {"gauss": "Gaussian", "t5": r"Student-$t$", "elliptical": "elliptical", "sparse": "sparse", "cluster": "clusters", "relu": "ReLU",
          "binfactor": "binary factor", "deepnet": "deep networks", "conv": "convolutional", "tabular": "tabular"}
    x = np.arange(len(order))
    for i, k in enumerate(order):
        bb = {b: bk[k][b] for b in bk[k] if b not in ("Spec-PFN", "n")}
        best = min(bb, key=bb.get)
        ax.plot([i, i], [bk[k]["Spec-PFN"], bb["Plug-in"]], color="#CBD5E1", lw=2.2, zorder=1)
        ax.scatter([i], [bb["Plug-in"]], s=S_B, color=COL["Plug-in"], zorder=3, edgecolor="white", lw=1.2)
        ax.scatter([i], [bb[best]], s=S_B * 0.85, color="#334155", marker="D", zorder=3, edgecolor="white", lw=1.2)
        shadow(ax.scatter([i], [bk[k]["Spec-PFN"]], s=S_F, color=FOCAL, zorder=4, edgecolor="white", lw=1.5))
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels([KN.get(k, k) for k in order], rotation=28, ha="right")
    ax.set_ylabel("RMSE, log effective rank")
    nwin = sum(bk[k]["Spec-PFN"] < min(v for b, v in bk[k].items() if b not in ("Spec-PFN", "n")) for k in order)
    ax.set_title("Lowest error in every synthetic family" if nwin == len(order) else
                 f"Lowest error in {nwin} of {len(order)} synthetic families", loc="left", fontsize=FS_T, pad=10)
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_, hi_ * 3.2)
    nice_log(ax, "y")
    hs = [Line2D([], [], marker="o", ls="", ms=14, color=FOCAL, mec="white", label="Spec-PFN"),
          Line2D([], [], marker="D", ls="", ms=10, color="#334155", mec="white", label="best classical (per family)"),
          Line2D([], [], marker="o", ls="", ms=12, color=COL["Plug-in"], mec="white", label="plug-in")]
    ax.legend(handles=hs, loc="upper left", frameon=False, fontsize=FS_S, ncol=3, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.1)
    ax.margins(x=0.04)
    letter(ax, "d", dx=-0.1)
    # e: by p/n
    ax = fig.add_subplot(gs[1, 4:7])
    style(ax, grid="y")
    bp = syn[FUN[0]]["by_pn"]
    keys = list(bp)
    mid = np.exp([bp[k]["mid"] for k in keys])
    lines = ["Plug-in", "Ledoit-Wolf", "Analytical NLS", "Richardson extrapolation", "Kong-Valiant"]
    for b in lines:
        ax.plot(mid, [bp[k][b] for k in keys], color=COL[b], lw=LW_B, marker="o", ms=MS_B, mec="white", mew=1.0, zorder=2)
    glow(ax.plot(mid, [bp[k]["Spec-PFN"] for k in keys], color=FOCAL, lw=LW_F, marker="o", ms=MS_F, mec="white", zorder=5)[0])
    end_labels(ax, mid[-1] * 1.15, [bp[keys[-1]][b] for b in lines + ["Spec-PFN"]], [NAME[b] for b in lines + ["Spec-PFN"]],
               [COL[b] for b in lines + ["Spec-PFN"]], gap=0.23, bold=("Spec-PFN",), fs=FS_S)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([0.1, 1, 10]); ax.set_xticklabels(["0.1", "1", "10"]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(top=ax.get_ylim()[1] * 3.0)
    nice_log(ax, "y")
    ax.set_xlabel(r"units per sample, $p/n$")
    ax.set_ylabel("RMSE, log effective rank")
    ax.set_title(r"Gain increases with $p/n$", loc="left", fontsize=FS_T, pad=10)
    ax.set_xlim(mid[0] / 1.5, mid[-1] * 6)
    letter(ax, "e", dx=-0.17)
    fig.savefig(path, dpi=300)
    return fig


# ======================================================================================= Fig. 3: real representations
def curves_panel(ax, pop, title, show_legend=False):
    cu = FD["curves"][pop]["curves"]
    tr = np.exp(FD["curves"][pop]["truth"])
    for k in ["Plug-in", "Nonlinear shrinkage", "Richardson extrapolation", "Kong-Valiant", "Spec-PFN"]:
        ns = np.array(sorted(map(int, cu[k])))
        m = np.array([cu[k][str(n)][0] if isinstance(list(cu[k])[0], str) else cu[k][n][0] for n in ns])
        s = np.array([cu[k][str(n)][1] if isinstance(list(cu[k])[0], str) else cu[k][n][1] for n in ns])
        f_ = k == "Spec-PFN"
        band(ax, ns, np.exp(m - s), np.exp(m + s), COL[k], a=0.22 if f_ else 0.09)
        ln = ax.plot(ns, np.exp(m), color=COL[k], lw=LW_F if f_ else LW_B, marker="o", ms=MS_F if f_ else MS_B, mec="white", mew=1.2, zorder=5 if f_ else 3)[0]
        if f_:
            glow(ln)
    ax.axhline(tr, color=INK, lw=LW_R, ls=(0, (5, 3)), zorder=4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([25, 100, 400, 1600]); ax.set_xticklabels(["25", "100", "400", "1.6k"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("sample size $n$")
    ax.set_title(title, loc="left", fontsize=FS_T, pad=10)
    ax.margins(y=0.06)
    nice_log(ax, "y")


def fig3(path, pops3):
    fig = plt.figure(figsize=(18, 9.8))
    gs = fig.add_gridspec(2, 3, hspace=0.49, wspace=0.34, left=0.07, right=0.985, top=0.825, bottom=0.084)
    for i, (pop, t) in enumerate(pops3):
        ax = fig.add_subplot(gs[0, i]); style(ax, grid="y")
        curves_panel(ax, pop, t)
        if i == 0:
            ax.set_ylabel("effective rank")
        letter(ax, "abc"[i], dx=-0.2 if i == 0 else -0.14)
        tr = np.exp(FD["curves"][pop]["truth"])
        ax.text(0.985, tr, "population", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=FS_S, color=INK)
    hs = [Line2D([], [], color=COL[k], lw=LW_F if k == "Spec-PFN" else LW_B, marker="o", ms=MS_F if k == "Spec-PFN" else MS_B, mec="white", label=NAME[k])
          for k in ["Spec-PFN", "Kong-Valiant", "Richardson extrapolation", "Nonlinear shrinkage", "Plug-in", "Simulation-based inversion"]]
    hs.append(Line2D([], [], color=OTHER, lw=LW_O, marker="o", ms=MS_O, mec="white", label="other classical estimators"))
    hs.append(Line2D([], [], color=INK, lw=LW_R, ls=(0, (5, 3)), label="population value"))
    hs.append(Patch(fc=mix(FOCAL, 0.25), ec="none", label="gain over strongest classical"))
    fig.legend(handles=hs, loc="upper center", ncol=5, frameon=False, fontsize=FS_S, bbox_to_anchor=(0.53, 1.02), handlelength=1.8, columnspacing=1.4)
    # d: pooled RMSE vs n
    ax = fig.add_subplot(gs[1, 0]); style(ax, grid="y")
    r = FD["real"][FUN[0]]["rmse_by_n"]
    ns = np.array(sorted(map(int, r["Spec-PFN"])))
    get = lambda k: np.array([r[k][str(n)] if str(n) in r[k] else r[k][n] for n in ns])
    lab_y = {}
    for k in BASE:
        hl = k in HL
        ax.plot(ns, get(k), color=COL[k] if hl else OTHER, lw=LW_B if hl else LW_O, marker="o", ms=MS_B if hl else MS_O, mec="white", mew=0.8, zorder=3 if hl else 2)
    ref_ = FD["real"][FUN[0]]["ref_baseline"]
    gradient_region(ax, list(zip(ns, get(ref_))) + list(zip(ns[::-1], get("Spec-PFN")[::-1])), FOCAL, a0=0.30, a1=0.10, direction="h", z=1)
    glow(ax.plot(ns, get("Spec-PFN"), color=FOCAL, lw=LW_F, marker="o", ms=MS_F, mec="white", zorder=5)[0])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(ax.get_ylim()[0] / 1.45, ax.get_ylim()[1])
    nice_log(ax, "y")
    ax.set_xlabel("sample size $n$"); ax.set_ylabel("RMSE, log effective rank")
    ax.set_title(f"{len(FD['pops'])} real populations, pooled", loc="left", fontsize=FS_T, pad=10)
    for k, dy in [("Spec-PFN", 1.0), ("Plug-in", 1.0)]:
        ax.text(ns[-1] * 1.08, get(k)[-1] * dy, NAME[k], color=COL[k], fontsize=FS_S, va="center", fontweight="semibold" if k == "Spec-PFN" else "normal")
    ax.set_xlim(ns[0] / 1.25, ns[-1] * 2.6)
    letter(ax, "d", dx=-0.2)
    # e: per-population scatter
    ax = fig.add_subplot(gs[1, 1]); style(ax, grid=None)
    pr_ = FD["real"][FUN[0]]["per_pop_rmse"]
    xs, ys = [], []
    for p_, v in pr_.items():
        b = min(BASE, key=lambda k: v[k])
        mo = FD["pops"][p_]["modality"]
        new = FD["pops"][p_]["set"] == "new"
        sc = ax.scatter(v[b], v["Spec-PFN"], s=S_F if new else S_B, marker=MOD_MK[mo], color=MOD_COL[mo] if new else "white",
                        edgecolor="white" if new else MOD_COL[mo], lw=1.3 if new else 2.2, zorder=4)
        if new:
            shadow(sc)
        xs.append(v[b]); ys.append(v["Spec-PFN"])
    lo, hi = min(xs + ys) / 1.5, max(xs + ys) * 7.5
    names_ = list(pr_)
    rr = np.array(ys) / np.array(xs)
    for i_, dx_, dy_, ha_ in [(int(np.argmin(rr)), 1.5, 0.85, "left"), (int(np.argmax(rr)), 2.4, 0.62, "left")]:
        ax.annotate(SHORT.get(names_[i_], names_[i_]).split(" (")[0].replace("MiniLM ", ""), xy=(xs[i_], ys[i_]), xytext=(xs[i_] * dx_, ys[i_] * dy_), fontsize=FS_S, color=INK,
                    ha=ha_, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.4, shrinkA=3, shrinkB=7), zorder=6)
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=LW_O, ls=(0, (4, 3)), zorder=1)
    gradient_region(ax, [(lo, lo), (hi, lo), (hi, hi)], FOCAL, a0=0.02, a1=0.17, direction="h", z=0)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    nice_log(ax, "x"); nice_log(ax, "y")
    ax.set_xlabel("RMSE, best classical estimator"); ax.set_ylabel("RMSE, Spec-PFN")
    w = FD["real"][FUN[0]]["wins"]
    ax.set_title("Per-population comparison", loc="left", fontsize=FS_T, pad=10)
    ax.text(0.97, 0.025, "Spec-PFN better", transform=ax.transAxes, ha="right", va="bottom", fontsize=FS_S, color=FOCAL)
    letter(ax, "e", dx=-0.2)
    MSHORT = {"images: pixels": "pixels", "random features": "random features", "trained network layers": "trained MLPs", "tabular": "tabular",
              "word embeddings": "word vectors", "pretrained vision network": "ResNet-18", "pretrained language model": "MiniLM"}
    hs = [Line2D([], [], marker=MOD_MK[m], ls="", ms=13, color=MOD_COL[m], mec=MOD_COL[m], label=MSHORT[m]) for m in MOD_COL if any(FD["pops"][p]["modality"] == m for p in FD["pops"])]
    hs.append(Line2D([], [], marker="o", ls="", ms=13, mfc="white", mec=MUTED, mew=2.2, label="development"))
    ax.legend(handles=hs, loc="upper left", ncol=2, frameon=False, fontsize=FS_S, handletextpad=0.0, borderaxespad=0.0, labelspacing=0.2,
              columnspacing=0.25, markerscale=0.85)
    # f: d90 pooled by n
    ax = fig.add_subplot(gs[1, 2]); style(ax, grid="y")
    r = FD["real"][FUN[1]]["rmse_by_n"]
    get = lambda k: np.array([r[k][str(n)] if str(n) in r[k] else r[k][n] for n in ns])
    for k in BASE:
        hl = k in HL
        ax.plot(ns, get(k), color=COL[k] if hl else OTHER, lw=LW_B if hl else LW_O, marker="o", ms=MS_B if hl else MS_O, mec="white", mew=0.8, zorder=3 if hl else 2)
    ref_ = FD["real"][FUN[1]]["ref_baseline"]
    gradient_region(ax, list(zip(ns, get(ref_))) + list(zip(ns[::-1], get("Spec-PFN")[::-1])), FOCAL, a0=0.30, a1=0.10, direction="h", z=1)
    glow(ax.plot(ns, get("Spec-PFN"), color=FOCAL, lw=LW_F, marker="o", ms=MS_F, mec="white", zorder=5)[0])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(ax.get_ylim()[0] / 1.45, ax.get_ylim()[1])
    nice_log(ax, "y")
    ax.set_xlabel("sample size $n$"); ax.set_ylabel(r"RMSE, log $d_{90}$")
    ax.set_title(r"Components for 90% variance ($d_{90}$)", loc="left", fontsize=FS_T, pad=10)
    for k in ("Spec-PFN", "Plug-in"):
        ax.text(ns[-1] * 1.08, get(k)[-1], NAME[k], color=COL[k], fontsize=FS_S, va="center", fontweight="semibold" if k == "Spec-PFN" else "normal")
    ax.set_xlim(ns[0] / 1.25, ns[-1] * 2.6)
    letter(ax, "f", dx=-0.2)
    fig.savefig(path, dpi=300)
    return fig


# ======================================================================================= Fig. 4: efficiency, calibration, ablations
ABL_NAME = {"Spec-PFN": "Spec-PFN (final)", "full (ablation settings)": "reference model",
            "with all representation-generator tasks": "all generator-based examples (46%)", "closed-form prior only": "closed-form populations only",
            "Spec-PFN closed-form model": "closed-form model", "no anchor (direct prediction)": "no anchor", "no classical estimators (spectral tokens only)": "no classical estimators",
            "no Kong-Valiant": "no Kong–Valiant", "no subsample learning curve": "no subsampling curve", "no marginal statistics": "no marginal statistics",
            "no eigenvalue-shape tokens": "no eigenvalue quantiles and shares", "neural-network head (MLP)": "MLP in place of trees"}
FAM_NAME = {"deep-network features": "deep networks", "CNN features": "convolutional", "tabular": "tabular", "cluster mixtures": "clusters",
            "ReLU features": "ReLU", "linear-transform families": "Gaussian-type", "binary factor": "binary factor"}


def fig4(path):
    fig = plt.figure(figsize=(18, 9.85))
    top = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.42, left=0.105, right=0.985, top=0.935, bottom=0.66)
    bot = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 0.9], wspace=0.62, left=0.175, right=0.985, top=0.475, bottom=0.12)
    # a: sample efficiency (horizontal strips; open = not reached by the largest n tried)
    ax = fig.add_subplot(top[0]); style(ax, grid="x")
    SE = FD["sample_efficiency"]
    ks = ["Plug-in", "Nonlinear shrinkage", "Kong-Valiant", "Richardson extrapolation"]
    lab = {"Plug-in": "plug-in", "Nonlinear shrinkage": "nonlinear\nshrinkage", "Kong-Valiant": "Kong–Valiant", "Richardson extrapolation": "Richardson\nextrapolation"}
    rng = np.random.default_rng(0)
    for i, k in enumerate(ks):
        yc = len(ks) - 1 - i
        v = np.array([SE[p]["100"][k][0] / 100 for p in SE if "100" in SE[p]])
        c = np.array([SE[p]["100"][k][1] for p in SE if "100" in SE[p]], bool)
        yy = yc + rng.uniform(-0.14, 0.14, len(v))
        ax.scatter(v[~c], yy[~c], s=70, color=COL[k], alpha=0.9, edgecolor="white", lw=0.8, zorder=3)
        ax.scatter(v[c], yy[c], s=70, facecolor="white", edgecolor=COL[k], lw=1.8, zorder=3)
        med = np.median(v)
        ax.plot([med, med], [yc - 0.24, yc + 0.24], color=INK, lw=3.4, zorder=4, solid_capstyle="round")
        ax.text(med, yc + 0.27, f"{med:.1f}×", ha="center", va="bottom", fontsize=FS_S, color=INK, fontweight="semibold", zorder=5)
    ax.axvline(1, color=FOCAL, lw=2, ls=(0, (4, 3)), zorder=1)
    ax.set_xscale("log"); nice_log(ax, "x")
    ax.set_yticks(range(len(ks))); ax.set_yticklabels([lab[k] for k in ks][::-1], fontsize=FS_S, linespacing=1.05)
    ax.set_ylim(-0.5, len(ks) - 0.25)
    ax.set_xlabel("samples needed / 100")
    ax.set_title("Samples to match Spec-PFN", loc="left", fontsize=FS_T, pad=10)
    letter(ax, "a", dx=-0.42)
    # b: conformal calibration on the test populations
    ax = fig.add_subplot(top[1]); style(ax, grid="both")
    cov, two = FD["coverage"], FD["coverage_two_stage"]
    lv = np.array([0.5, 0.68, 0.8, 0.9, 0.95])
    ys = []
    for fn, mk in [(FUN[0], "o"), (FUN[1], "s")]:
        y1 = [cov[fn][str(l)]["new"] for l in lv]; y2 = [two[fn]["dev->new"][str(l)]["coverage"] for l in lv]
        ax.plot(lv, y1, color=mix(FOCAL, 0.42), lw=3.0, marker=mk, ms=9, mec="white", zorder=3)
        glow(ax.plot(lv, y2, color=FOCAL, lw=LW_F, marker=mk, ms=MS_F, mec="white", zorder=4)[0])
        ys += y1 + y2
    lo_ = min(0.36, min(ys) - 0.04)
    ax.plot([lo_, 1], [lo_, 1], color=MUTED, lw=LW_O, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(lo_, 1.0); ax.set_ylim(0.08, 1.0)
    ax.set_xlabel("nominal coverage (%)"); ax.set_ylabel("coverage (%)")
    _pct = plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}")
    ax.xaxis.set_major_formatter(_pct); ax.yaxis.set_major_formatter(_pct)
    ax.set_title("Coverage, test populations", loc="left", fontsize=FS_T, pad=10)
    l1 = ax.legend(handles=[Line2D([], [], color=FOCAL, lw=LW_F, label="real-data calibration"),
                            Line2D([], [], color=mix(FOCAL, 0.42), lw=3.0, label="synthetic calibration")],
                   loc="lower right", frameon=False, fontsize=FS_S, handlelength=1.2, borderaxespad=0.05)
    ax.add_artist(l1)
    ax.legend(handles=[Line2D([], [], color=MUTED, lw=0, marker="o", ms=10, label="effective rank"),
                       Line2D([], [], color=MUTED, lw=0, marker="s", ms=10, label=r"$d_{90}$")],
              loc="upper left", frameon=False, fontsize=FS_S, handletextpad=0.2, borderaxespad=0.1)
    letter(ax, "b", dx=-0.31)
    # c: two-member ensemble vs its members
    ax = fig.add_subplot(top[2]); style(ax, grid="y")
    M = FD["members"]
    groups = [(FUN[0], "dev"), (FUN[0], "new"), (FUN[1], "dev"), (FUN[1], "new")]
    mem = [("closed-form model", "#94A3B8", "closed-form prior"), ("mixed-prior model", mix(FOCAL, 0.5), "mixed prior"), ("ensemble", FOCAL, "average")]
    w = 0.25
    for i, (fn, st) in enumerate(groups):
        for j, (k, c, _) in enumerate(mem):
            gradient_bar(ax, i + (j - 1) * w, M[fn][st][k], w * 0.86, c)
    ax.set_xticks(range(4)); ax.set_xticklabels(["dev.", "test", "dev.", "test"], fontsize=FS_S)
    from matplotlib.transforms import blended_transform_factory as _btf
    for xg, lab_ in ((0.5, "effective rank"), (2.5, "$d_{90}$")):
        ax.text(xg, -0.25, lab_, transform=_btf(ax.transData, ax.transAxes), ha="center", va="top", fontsize=FS_L, color=INK)
    ax.set_xlim(-0.55, 3.55); ax.set_ylim(0, max(M[fn][st][k] for fn, st in groups for k, _, _ in mem) * 1.5)
    ax.set_ylabel("RMSE")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else f"{v:.2f}"))
    ax.set_title("Two models averaged", loc="left", fontsize=FS_T, pad=10)
    ax.legend(handles=[Patch(fc=c, label=l) for _, c, l in mem], loc="upper left", frameon=False, fontsize=FS_S, ncol=2,
              columnspacing=0.8, handlelength=1.2, borderaxespad=0.1)
    letter(ax, "c", dx=-0.24)
    # d: ablations of the mixed-prior model (band = five models trained on 80% subsets)
    ax = fig.add_subplot(bot[0]); style(ax, grid="x")
    AR = FD["ablation_real"]
    ref = AR["full (ablation settings)"]["all"]
    sr = FD["scaling"]["seed_real"]
    keep = sorted([k for k in ABL_NAME if k in AR and k not in ("Spec-PFN", "Spec-PFN closed-form model", "Spec-PFN mixed-prior model")], key=lambda k: AR[k]["all"])
    y = np.arange(len(keep))[::-1]
    ax.axvspan(min(sr), max(sr), color=mix(FOCAL, 0.14), lw=0, zorder=0)
    for yy, k in zip(y, keep):
        v = AR[k]["all"]
        c = FOCAL if k == "full (ablation settings)" else mix(FOCAL, 0.5)
        ax.plot([ref, v], [yy, yy], color=mix(c, 0.6), lw=3, zorder=2)
        sc = ax.scatter([v], [yy], s=S_F if k == "full (ablation settings)" else S_B, color=c, edgecolor="white", lw=1.3, zorder=3)
        if k == "full (ablation settings)":
            shadow(sc)
    ax.axvline(ref, color=FOCAL, lw=1.6, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(y); ax.set_yticklabels([ABL_NAME[k] for k in keep], fontsize=FS_S)
    ax.set_xlabel("RMSE on real populations")
    ax.set_title("Changing one component", loc="left", fontsize=FS_T, pad=10)
    ax.margins(x=0.1, y=0.04)
    letter(ax, "d", dx=-0.86)
    # e: population family held out of the prior
    ax = fig.add_subplot(bot[1]); style(ax, grid="y")
    LK = FD["loko"]
    ks = sorted(LK, key=lambda k: -LK[k]["best_bank"])
    for i, k in enumerate(ks):
        v = LK[k]
        ax.plot([i, i], [min(v["included"], v["loko"]), v["best_bank"]], color="#CBD5E1", lw=2.4, zorder=1)
        ax.scatter([i], [v["best_bank"]], s=S_B * 0.85, marker="D", color="#334155", edgecolor="white", lw=1.2, zorder=3)
        ax.scatter([i], [v["loko"]], s=S_F * 0.9, facecolor="white", edgecolor=FOCAL, lw=2.6, zorder=4)
        shadow(ax.scatter([i], [v["included"]], s=S_F * 0.9, color=FOCAL, edgecolor="white", lw=1.3, zorder=5))
    ax.set_yscale("log")
    ax.set_xticks(range(len(ks))); ax.set_xticklabels([FAM_NAME.get(k, k) for k in ks], rotation=35, ha="right", fontsize=FS_S)
    ax.set_ylabel("RMSE, log effective rank")
    nb = sum(LK[k]["loko"] < LK[k]["best_bank"] for k in ks)
    ax.set_title("Family group held out of the prior", loc="left", fontsize=FS_T, pad=10)
    lo_, hi_ = ax.get_ylim(); ax.set_ylim(lo_, hi_ * 2.6); nice_log(ax, "y")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=13, color=FOCAL, mec="white", label="in prior"),
                       Line2D([], [], marker="o", ls="", ms=13, mfc="white", mec=FOCAL, mew=2.4, label="held out"),
                       Line2D([], [], marker="D", ls="", ms=10, color="#334155", mec="white", label="best classical")],
              loc="upper right", frameon=False, fontsize=FS_S, ncol=1, borderaxespad=0.1, labelspacing=0.25, handletextpad=0.2)
    ax.margins(x=0.06)
    letter(ax, "e", dx=-0.2)
    # f: training-set size (3 random subsets per size)
    ax = fig.add_subplot(bot[2]); style(ax, grid="y")
    SZ = FD["scaling"]
    m = np.array(SZ["tasks"], float)
    ends = []
    for key, c in (("synthetic", mix(FOCAL, 0.5)), ("real", FOCAL)):
        yv, sd = np.array(SZ[key]), np.array(SZ[key + "_sd"])
        band(ax, m, yv - sd, yv + sd, c, a=0.22)
        ln = ax.plot(m, yv, color=c, lw=LW_F if key == "real" else 3.0, marker="o", ms=MS_F if key == "real" else 9, mec="white", zorder=4)[0]
        if key == "real":
            glow(ln)
        ends.append(yv[-1])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(m[0] / 1.3, m[-1] * 3.9)
    ax.set_xticks([1000, 4000, 16000]); ax.set_xticklabels(["1k", "4k", "16k"]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.margins(y=0.15); nice_log(ax, "y", subs=(1, 1.2, 1.5, 2))
    end_labels(ax, m[-1] * 1.3, ends, ["synthetic", "real"], [mix(FOCAL, 0.5), FOCAL], gap=0.03, fs=FS_S, bold=("real",))
    ax.set_xlabel("training examples"); ax.set_ylabel("RMSE, log effective rank")
    ax.set_title("Error and training-set size", loc="left", fontsize=FS_T, pad=10)
    letter(ax, "f", dx=-0.3)
    fig.savefig(path, dpi=300)
    return fig


# ======================================================================================= Fig. 5: applications
def fig5(path):
    fig = plt.figure(figsize=(18, 10.0))
    gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.36, left=0.07, right=0.985, top=0.925, bottom=0.095)
    gb = gs[1, :].subgridspec(1, 3, width_ratios=[1, 1, 0.9], wspace=0.55)
    # a: depth profile
    ax = fig.add_subplot(gs[0, 0]); style(ax, grid="y")
    D = FD["depth"]
    L = D["layers"]; x = np.arange(len(L)); n = 100
    tr = np.exp([D["res"][f"{l}|{n}"]["truth"][0] for l in L])
    def ms_(k):
        a = np.array([np.array(D["res"][f"{l}|{n}"]["spec"])[:, 0] if k == "Spec-PFN" else np.array(D["res"][f"{l}|{n}"]["bank"])[:, ["Plug-in", "Ledoit-Wolf", "OAS", "Analytical NLS", "Cross-validated PCA", "Half-sample jackknife", "Richardson extrapolation", "Kong-Valiant"].index(k), 0] for l in L])
        return a.mean(1), a.std(1)
    for k in ["Plug-in", "Kong-Valiant", "Spec-PFN"]:
        m_, s_ = ms_(k)
        f_ = k == "Spec-PFN"
        band(ax, x, np.exp(m_ - s_), np.exp(m_ + s_), COL[k], a=0.22 if f_ else 0.10)
        ln = ax.plot(x, np.exp(m_), color=COL[k], lw=LW_F if f_ else LW_B, marker="o", ms=MS_F if f_ else MS_B, mec="white", zorder=5 if f_ else 3)[0]
        if f_:
            glow(ln)
    ax.plot(x, tr, color=INK, lw=LW_R, ls=(0, (5, 3)), marker="_", ms=16, mew=2.4, zorder=4)
    ax.set_yscale("log"); nice_log(ax, "y")
    ax.set_xticks(x); ax.set_xticklabels(["stem"] + [f"{i // 2 + 1}.{i % 2 + 1}" for i in range(8)])
    ax.set_xlabel("ResNet-18 block (CIFAR-10 images)"); ax.set_ylabel("effective rank")
    ax.set_title("Depth profile from 100 images", loc="left", fontsize=FS_T, pad=10)
    hs = [Line2D([], [], color=INK, lw=LW_R, ls=(0, (5, 3)), label="all 10k images"),
          Line2D([], [], color=FOCAL, lw=LW_F, marker="o", ms=MS_F, mec="white", label="Spec-PFN"),
          Line2D([], [], color=COL["Kong-Valiant"], lw=LW_B, marker="o", ms=MS_B, mec="white", label="Kong–Valiant"),
          Line2D([], [], color=COL["Plug-in"], lw=LW_B, marker="o", ms=MS_B, mec="white", label="plug-in")]
    ax.legend(handles=hs, loc="lower right", frameon=False, fontsize=FS_S, labelspacing=0.3, handlelength=1.6, borderaxespad=0.1)
    letter(ax, "a", dx=-0.2)
    # b: training dynamics
    ax = fig.add_subplot(gs[0, 1]); style(ax, grid="y")
    Y = FD["dynamics"]
    st = np.array(Y["steps"])
    for lay, a_ in (("H1", 1.0),):
        r = Y["res"][f"{lay}|100"]
        tr = np.exp(r["truth"])
        sp = np.array(r["spec"]); pb = np.array(r["bank"])[:, :, 0]; kv = np.array(r["bank"])[:, :, 7]
        for arr, k in ((pb, "Plug-in"), (kv, "Kong-Valiant"), (sp, "Spec-PFN")):
            f_ = k == "Spec-PFN"
            band(ax, st, np.exp(arr.mean(1) - arr.std(1)), np.exp(arr.mean(1) + arr.std(1)), COL[k], a=0.22 if f_ else 0.10)
            ln = ax.plot(st, np.exp(arr.mean(1)), color=COL[k], lw=LW_F if f_ else LW_B, marker="o", ms=MS_F if f_ else MS_B, mec="white", zorder=5 if f_ else 3)[0]
            if f_:
                glow(ln)
        ax.plot(st, tr, color=INK, lw=LW_R, ls=(0, (5, 3)), zorder=4)
    ax.set_xscale("log"); ax.set_yscale("log"); nice_log(ax, "x", subs=(1,)); nice_log(ax, "y")
    ax.set_xlabel("training step"); ax.set_ylabel("effective rank")
    ax.set_title("Training dynamics, hidden layer 1", loc="left", fontsize=FS_T, pad=10)
    letter(ax, "b", dx=-0.2)
    # c: error over the 20 network states (2 layers x 10 checkpoints), by sample size
    ax = fig.add_subplot(gs[0, 2]); style(ax, grid="y")
    ks = ["Plug-in", "Kong-Valiant", "Analytical NLS", "Richardson extrapolation", "Spec-PFN"]
    ns = np.array([50, 100, 200])
    for k in ks:
        yv_ = np.array([Y["rmse"][str(n)][k] for n in ns])
        f_ = k == "Spec-PFN"
        ln = ax.plot(ns, yv_, color=COL[k], lw=LW_F if f_ else LW_B, marker="o", ms=MS_F if f_ else MS_B, mec="white", zorder=5 if f_ else 3)[0]
        if f_:
            glow(ln)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlim(ns[0] / 1.15, ns[-1] * 3.4)
    ax.set_ylim(0.045, 1.4); nice_log(ax, "y")
    end_labels(ax, ns[-1] * 1.12, [Y["rmse"]["200"][k] for k in ks], [NAME[k] for k in ks], [COL[k] for k in ks], gap=0.16, bold=("Spec-PFN",))
    ax.set_xlabel("sample size $n$"); ax.set_ylabel("RMSE, log effective rank")
    ax.set_title("Error over 20 network states", loc="left", fontsize=FS_T, pad=10)
    letter(ax, "c", dx=-0.2)
    # d: Vendi vs n
    ax = fig.add_subplot(gb[0]); style(ax, grid="y")
    V = FD["vendi"]
    sets = [s for s in V["sets"]]
    pick = {}
    for s in sets:
        pick.setdefault(len(s), s)
    nsv = [25, 50, 100, 200, 400]
    shades = {1: 0.45, 4: 0.72, 10: 1.0}
    for k_ in (1, 4, 10):
        s = pick[k_]
        key = "-".join(map(str, s))
        tr = np.exp(V["res"][f"{key}|{nsv[0]}"]["truth"])
        sp = np.array([np.exp(np.mean(V["res"][f"{key}|{n}"]["spec"])) for n in nsv])
        pl = np.array([np.exp(np.mean(np.array(V["res"][f"{key}|{n}"]["bank"])[:, 0])) for n in nsv])
        ax.plot(nsv, pl, color=mix(COL["Plug-in"], shades[k_]), lw=LW_B, ls=(0, (4, 2)), marker="o", ms=MS_B, mec="white", zorder=3)
        glow(ax.plot(nsv, sp, color=mix(FOCAL, shades[k_]), lw=LW_F, marker="o", ms=MS_F, mec="white", zorder=5)[0], color=mix(FOCAL, shades[k_]))
        ax.plot([nsv[-1] * 1.25, nsv[-1] * 1.6], [tr, tr], color=INK, lw=3, zorder=4)
        ax.text(nsv[-1] * 1.75, tr, f"{k_} class" + ("es" if k_ > 1 else ""), va="center", fontsize=FS_S, color=INK)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(nsv); ax.set_xticklabels([str(n) for n in nsv]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlim(20, 1700)
    ax.set_ylim(6.2, ax.get_ylim()[1])
    nice_log(ax, "y")
    ax.set_xlabel("sample size $n$"); ax.set_ylabel("Vendi score (cosine kernel)")
    ax.set_title("Accurate from 50 images", loc="left", fontsize=FS_T, pad=10)
    hs = [Line2D([], [], color=FOCAL, lw=LW_F, marker="o", ms=MS_F, mec="white", label="Spec-PFN"),
          Line2D([], [], color=COL["Plug-in"], lw=LW_B, ls=(0, (4, 2)), marker="o", ms=MS_B, mec="white", label="sample Vendi"),
          Line2D([], [], color=INK, lw=3, label="population value")]
    ax.legend(handles=hs, loc="lower right", frameon=False, fontsize=FS_S, labelspacing=0.3, borderaxespad=0.1)
    letter(ax, "d", dx=-0.2)
    # e: estimate vs truth at n = 50
    ax = fig.add_subplot(gb[1]); style(ax, grid=None)
    T_, SP, PL = [], [], []
    for s in sets:
        key = "-".join(map(str, s))
        r = V["res"][f"{key}|50"]
        T_.append(np.exp(r["truth"])); SP.append(np.exp(np.mean(r["spec"]))); PL.append(np.exp(np.mean(np.array(r["bank"])[:, 0])))
    lo, hi = min(T_ + SP + PL) / 1.12, max(T_ + SP + PL) * 1.12
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=LW_O, ls=(0, (4, 3)), zorder=1)
    ax.scatter(T_, PL, s=S_B, color=COL["Plug-in"], edgecolor="white", lw=1, zorder=3, label="sample Vendi")
    shadow(ax.scatter(T_, SP, s=S_F * 0.85, color=FOCAL, edgecolor="white", lw=1.2, zorder=4, label="Spec-PFN"))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); nice_log(ax, "x"); nice_log(ax, "y")
    ax.set_xlabel("population Vendi score"); ax.set_ylabel("estimate from 50 images")
    ax.set_title(f"{len(sets)} class subsets, $n=50$", loc="left", fontsize=FS_T, pad=10)
    ax.legend(loc="upper left", frameon=False, fontsize=FS_S, handletextpad=0.2)
    letter(ax, "e", dx=-0.2)
    # f: pairwise ordering accuracy (open = both sets drawn with the same n, filled = different n)
    ax = fig.add_subplot(gb[2]); style(ax, grid="x")
    ks = ["Spec-PFN", "Ledoit-Wolf", "Analytical NLS", "Kong-Valiant", "Richardson extrapolation", "Plug-in"]
    yv = np.arange(len(ks))[::-1]
    for yy, k in zip(yv, ks):
        a_, b_ = V["pair_acc_equal"][k] * 100, V["pair_acc_unequal"][k] * 100
        ax.plot([b_, a_], [yy, yy], color=mix(COL[k], 0.5), lw=3.2, zorder=2, solid_capstyle="round")
        ax.scatter([a_], [yy], s=S_F * 0.9, facecolor="white", edgecolor=COL[k], lw=2.6, zorder=3)
        sc = ax.scatter([b_], [yy], s=S_F, color=COL[k], edgecolor="white", lw=1.3, zorder=4)
        if k == "Spec-PFN":
            shadow(sc)
    ax.set_yticks(yv); ax.set_yticklabels([NAME[k].replace("Richardson extrapolation", "Richardson\nextrapolation") if k != "Plug-in" else "sample Vendi" for k in ks], fontsize=FS_S, linespacing=1.0)
    ax.set_xlim(50, 100); ax.set_ylim(-0.6, len(ks) - 0.4)
    ax.set_xlabel("pairs ordered correctly (%)")
    ax.set_title("Ordering sets by diversity", loc="left", fontsize=FS_T, pad=10)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=13, mfc="white", mec=INK, mew=2.4, label=r"same $n$"),
                       Line2D([], [], marker="o", ls="", ms=13, color=INK, mec="white", label=r"different $n$")],
              loc="upper left", frameon=False, fontsize=FS_S, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.3)
    letter(ax, "f", dx=-0.55)
    fig.savefig(path, dpi=300)
    return fig

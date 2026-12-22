"""Figure 1, the schematic of Spec-PFN.  One unit of the canvas is 0.1 in.  Output: figures/"""

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

plt.rcParams.update(
    {
        "font.family": "Inter",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Inter",
        "mathtext.it": "Inter:italic",
        "mathtext.bf": "Inter:bold",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.bbox": "standard",
    }
)
INK, MUTED = "#1F2430", "#4E525A"
PAL = {
    "prior": "#2C4A73",
    "sample": "#3F7693",
    "features": "#4C7F73",
    "bank": "#A9752C",
    "anchor": "#B0563F",
    "corr": "#7A1F3D",
    "out": "#3B6350",
}
FS_T, FS_B, FS_S = 21.5, 20.5, 18.5  # stage title, formulas, names
W, H = 180, 89
INSIDE = []  # (text, x0, x1): every text with the box that has to hold it


def mix(c, t, w="white"):
    c, w = np.array(to_rgb(c)), np.array(to_rgb(w))
    return tuple(w + (c - w) * t)


def rbox(x, y, w, h, r=1.6, **kw):
    b = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", **kw)
    ax.add_patch(b)
    return b


def text(x, y, s, box=None, **kw):
    t = ax.text(x, y, s, **{"ha": "center", "va": "center", "fontsize": FS_S, "color": INK, "zorder": 20, **kw})
    if box:
        INSIDE.append((t, *box))
    return t


def card(x, y, w, h, key, num, title):
    dark = PAL[key]
    rbox(x + 0.45, y - 0.55, w, h, fc=INK, ec="none", alpha=0.07, zorder=1)
    box = rbox(x, y, w, h, fc="white", ec=mix(dark, 0.45), lw=1.6, zorder=2)
    cm = LinearSegmentedColormap.from_list("g", [mix(dark, 0.03), mix(dark, 0.13)])
    im = ax.imshow(
        np.linspace(0, 1, 256)[:, None],
        extent=(x, x + w, y, y + h),
        origin="lower",
        cmap=cm,
        aspect="auto",
        zorder=3,
        interpolation="bicubic",
    )
    im.set_clip_path(box)
    rbox(x, y + h - 1.0, w, 1.0, r=0.5, fc=dark, ec="none", zorder=4)
    ax.add_patch(Circle((x + 3.3, y + h - 4.9), 2.0, fc=dark, ec="white", lw=1.6, zorder=19))
    text(x + 3.3, y + h - 5.0, num, color="white", fontweight="bold")
    text(x + 6.2, y + h - 4.9, title, box=(x, x + w), ha="left", fontsize=FS_T, fontweight="semibold", color=dark)
    return dark


def chips(x, y, items, key, gap=0.8, pad=1.05, h=4.1, widths=None, fs=FS_S):
    """a row of names, each in a pill as wide as its text."""
    for k, s in enumerate(items):
        t = text(0, y - 0.05, s, ha="left", fontsize=fs)
        w = widths[k] if widths else t.get_window_extent(REN).width / fig.dpi * 10 + 2 * pad
        t.set_position((x + w / 2, y - 0.05))
        t.set_ha("center")
        INSIDE.append((t, x, x + w))
        rbox(x, y - h / 2, w, h, r=1.6, fc="white", ec=mix(PAL[key], 0.55), lw=1.3, zorder=10)
        x += w + gap
    return x - gap


def arrow(p0, p1, color, lw=3.0, ls="-", ms=26):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>",
            mutation_scale=ms,
            lw=lw,
            color=color,
            linestyle=ls,
            zorder=15,
            shrinkA=0,
            shrinkB=0,
        )
    )


def inset(x, y, w, h, xl, yl):
    a = ax.inset_axes([x, y, w, h], transform=ax.transData, zorder=12)
    a.set_xticks([])
    a.set_yticks([])
    a.patch.set_alpha(0)
    a.set_xlim(*xl)
    a.set_ylim(*yl)
    for s in a.spines.values():
        s.set_visible(False)
    return a


fig = plt.figure(figsize=(W / 10, H / 10))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
REN = fig.canvas.get_renderer()
YB, YT, GAP = 17.0, 78.0, 3.9  # main row and the space for an arrow between two stages
X1, W1 = 1.0, 37.6
X2, W2 = X1 + W1 + GAP, 19.3
X3, WB, WA = X2 + W2 + GAP, 42.4, 18.7
W3 = WB + GAP + WA
X5, W5 = X3 + W3 + GAP, 22.4
X6 = X5 + W5 + GAP
W6 = W - 1.2 - X6

# ---------------------------------------- 1. synthetic populations
c = card(X1, YB, W1, YT - YB, "prior", "1", "Population prior")
text(X1 + 1.6, YT - 11.2, "spectrum families", ha="left", color=MUTED)
i = np.arange(1, 41)
wf = (W1 - 3.2 - 3 * 0.9) / 4
for k, cv in enumerate(
    [
        i**-1.2,
        np.r_[np.full(4, 4.0), np.full(36, 0.6)],
        np.repeat([1.0, 0.45, 0.12, 0.04], 10),
        0.85 + 0.15 * np.exp(-i / 30),
    ]
):
    x = X1 + 1.6 + k * (wf + 0.9)
    rbox(x, YT - 22.4, wf, 8.6, r=1.0, fc="white", ec=mix(c, 0.55), lw=1.3, zorder=10)
    a = inset(x, YT - 22.4, wf, 8.6, (0, 1), (0, 1))
    xs = np.linspace(0.14, 0.86, 40)
    ys = 0.14 + 0.68 * cv / cv.max()
    a.fill_between(xs, 0.14, ys, color=c, alpha=0.16, lw=0)
    a.plot(xs, ys, color=c, lw=2.8, solid_capstyle="round")
text(X1 + 1.6, YT - 27.0, "data generators", ha="left", color=MUTED)
wl = 20.4
wr = W1 - 3.2 - 0.9 - wl
for k, row in enumerate(
    [
        ("heavy-tailed", "Gaussian"),
        ("binary factor", "clusters"),
        ("convolutional", "ReLU"),
        ("deep networks", "tabular"),
    ]
):
    chips(X1 + 1.6, YT - 31.9 - k * 5.0, row, "prior", gap=0.9, widths=(wl, wr))
rbox(X1 + 1.6, YB + 1.8, W1 - 3.2, 6.0, fc=c, ec="none", zorder=10)
text(
    X1 + W1 / 2,
    YB + 4.8,
    r"known target  $\theta(\Sigma)$",
    box=(X1 + 1.6, X1 + W1 - 1.6),
    fontsize=FS_B,
    color="white",
    fontweight="semibold",
)

# ---------------------------------------- 2. sample, or a representation at test time
HR = 15.5
Y2 = YB + HR + GAP
c = card(X2, Y2, W2, YT - Y2, "sample", "2", "Sample")
rng = np.random.default_rng(4)
M = rng.standard_normal((7, 12)) @ np.diag(np.linspace(1.6, 0.4, 12)) + 0.6 * np.outer(
    rng.standard_normal(7), rng.standard_normal(12)
)
a = inset(X2 + 5.0, Y2 + 8.6, W2 - 6.6, YT - Y2 - 18.6, (0, 12), (0, 7))
a.pcolormesh(
    np.arange(13),
    np.arange(8),
    M,
    cmap=LinearSegmentedColormap.from_list("s", ["#E4EDF2", "#7FA9BF", "#24506B"]),
    edgecolors="white",
    linewidth=1.6,
)
for p0, p1 in (((X2 + 5.0, Y2 + 7.0), (X2 + W2 - 1.6, Y2 + 7.0)), ((X2 + 3.7, Y2 + 8.6), (X2 + 3.7, YT - 10.0))):
    ax.add_patch(
        FancyArrowPatch(
            p0, p1, arrowstyle="<|-|>", mutation_scale=15, lw=1.7, color=MUTED, zorder=13, shrinkA=0, shrinkB=0
        )
    )
text(X2 + 5.0 + (W2 - 6.6) / 2, Y2 + 3.7, r"$p$ units", box=(X2, X2 + W2))
text(X2 + 1.9, (Y2 + 8.6 + YT - 10.0) / 2, r"$n$", fontsize=FS_B)
rbox(X2, YB, W2, HR, fc="white", ec=mix(PAL["sample"], 0.6), lw=1.9, ls=(0, (4, 3)), zorder=3)
for hh, xx, ww, t_ in ((8.4, 2.4, 2.9, 0.25), (6.6, 6.2, 2.9, 0.42), (4.8, 10.0, 2.9, 0.6), (8.4, 13.8, 3.4, 1.0)):
    rbox(X2 + xx, YB + 9.7 - hh / 2, ww, hh, r=0.6, fc=mix(PAL["sample"], t_), ec="none", zorder=4)
text(X2 + 15.5, YB + 9.7, "z", color="white", fontweight="bold")
text(X2 + W2 / 2, YB + 2.7, "representation", box=(X2, X2 + W2), color=MUTED)
arrow((X2 + W2 / 2, YB + HR + 0.3), (X2 + W2 / 2, Y2 - 0.3), PAL["sample"])

# ---------------------------------------- 3. spectral features
HB = 36.6
Y3 = YB + HB + GAP - 0.4
H3 = YT - Y3
c = card(X3, Y3, W3, H3, "features", "3", "Invariant spectral features")
chips(X3 + 1.6, Y3 + 9.0, ["eigenvalue quantiles", "leading shares"], "features")
chips(X3 + 1.6, Y3 + 3.8, ["spectral moments", "marginal statistics"], "features")
ev = np.array([6.0, 3.2, 2.1, 1.5, 1.1, 0.85, 0.66, 0.5])
a = inset(X3 + W3 - 11.2, Y3 + 1.8, 9.6, H3 - 4.6, (-0.6, 7.6), (0, 6.3))
a.bar(np.arange(8), ev, color=[mix(c, 0.95 - 0.07 * k) for k in range(8)], width=0.74)
text(X3 + W3 - 5.6, Y3 + H3 - 5.4, r"$\hat\lambda$", fontsize=FS_T, color=c)

# ---------------------------------------- 4. classical estimators
c = card(X3, YB, WB, HB, "bank", "4", "Classical estimator bank")
for k, row in enumerate(
    [
        ("plug-in", "Ledoit–Wolf", "OAS"),
        ("nonlinear shrinkage", "CV-PCA"),
        ("Kong–Valiant", "jackknife"),
        ("Richardson extrapolation",),
    ]
):
    INSIDE.append((None, X3, X3 + WB, chips(X3 + 1.6, YB + HB - 11.6 - k * 5.1, row, "bank")))
text(X3 + 1.6, YB + 4.0, "subsampling", ha="left", color=MUTED)
xs = X3 + np.array([20.6, 28.4, 36.6])
ax.plot(xs, [YB + 5.4] * 3, color=mix(c, 0.55), lw=2.6, zorder=11)
for x, s in zip(xs, (r"$n$", r"$n/2$", r"$n/4$")):
    ax.scatter([x], [YB + 5.4], s=150, color=c, zorder=12, edgecolor="white", lw=1.6)
    text(x, YB + 2.5, s)

# ---------------------------------------- 5. anchor
X4 = X3 + WB + GAP
c = card(X4, YB, WA, HB, "anchor", "5", "Anchor")
vals = np.array([0.12, 0.27, 0.36, 0.47, 0.56, 0.63, 0.72, 0.9])
sel = [3, 4, 6]
a = inset(X4 + 1.6, YB + 10.4, WA - 3.2, HB - 20.0, (0.0, 1.0), (-0.07, 1.0))
a.axvline(np.median(vals[sel]), color=mix(c, 0.6), lw=2.4, ls=(0, (3, 2)))
for k, v in enumerate(vals):
    on = k in sel
    a.scatter(
        [v],
        [k * 0.13],
        s=190 if on else 105,
        color=c if on else "white",
        edgecolor="white" if on else mix(c, 0.6),
        lw=1.4 if on else 2.0,
        zorder=3,
    )
text(X4 + WA / 2, YB + 7.0, r"$m$ = median", box=(X4, X4 + WA), fontweight="semibold")
text(X4 + WA / 2, YB + 3.0, "of 3 estimates", box=(X4, X4 + WA), color=MUTED)

# ---------------------------------------- 6. correction by boosted trees
c = card(X5, YB, W5, YT - YB, "corr", "6", "Correction")
for k, s in enumerate(("gradient-boosted", "trees, one model", "for each prior")):
    text(X5 + W5 / 2, YT - 11.2 - k * 3.6, s, box=(X5, X5 + W5), color=MUTED)
a = inset(X5 + 1.6, YB + 14.6, W5 - 3.2, 26.0, (0, 19.4), (0, 26))


def tree(x0, y0, s, col):
    pts = [
        (x0, y0),
        (x0 - 2 * s, y0 - 2 * s),
        (x0 + 2 * s, y0 - 2 * s),
        (x0 - 3 * s, y0 - 4 * s),
        (x0 - s, y0 - 4 * s),
        (x0 + s, y0 - 4 * s),
        (x0 + 3 * s, y0 - 4 * s),
    ]
    for p, q in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)):
        a.plot(*zip(pts[p], pts[q]), color=mix(col, 0.55), lw=2.2, zorder=1)
    for k, (xx, yy) in enumerate(pts):
        a.scatter(
            [xx],
            [yy],
            s=125 if k < 3 else 100,
            color=col if k < 3 else mix(col, 0.5),
            edgecolor="white" if k < 3 else col,
            lw=1.3,
            zorder=2,
        )


for x0, y0 in ((5.6, 25.0), (13.8, 16.6), (5.6, 8.2)):
    tree(x0, y0, 1.55, c)
for x0, y0 in ((13.8, 21.4), (4.6, 13.0)):
    a.text(x0, y0, "+", fontsize=30, color=c, ha="center", va="center", fontweight="bold")
text(X5 + W5 / 2, YB + 9.0, r"$\Delta = f\,(\mathrm{features},$", box=(X5, X5 + W5), fontsize=FS_B)
text(X5 + W5 / 2, YB + 4.4, r"$\mathrm{estimates},\, m)$", box=(X5, X5 + W5), fontsize=FS_B)

# ---------------------------------------- 7. averaged estimate and conformal interval
c = card(X6, YB, W6, YT - YB, "out", "7", "Output")
text(X6 + W6 / 2, YT - 11.2, "average of", box=(X6, X6 + W6), color=MUTED)
text(X6 + W6 / 2, YT - 14.8, "two models", box=(X6, X6 + W6), color=MUTED)
a = inset(X6 + 1.4, YB + 23.0, W6 - 2.8, 18.6, (-3, 3), (-0.24, 1.12))
xx = np.linspace(-3, 3, 200)
inn = abs(xx) < 1.64
a.fill_between(xx, 0, np.exp(-(xx**2) / 2), color=mix(c, 0.2), lw=0)
a.fill_between(xx[inn], 0, np.exp(-xx[inn] ** 2 / 2), color=mix(c, 0.5), lw=0)
a.plot([0, 0], [0, 1], color=c, lw=3.4)
a.scatter([0], [1], s=170, color=c, edgecolor="white", lw=1.6, zorder=3)
a.plot([-1.64, 1.64], [-0.14, -0.14], color=c, lw=2.8)
for v in (-1.64, 1.64):
    a.plot([v, v], [-0.2, -0.08], color=c, lw=2.8)
text(X6 + W6 / 2, YB + 18.2, r"$\hat{\theta} = \overline{m + \Delta}$", box=(X6, X6 + W6), fontsize=FS_B + 1)
text(X6 + W6 / 2, YB + 12.4, r"$\pm\, q\,\hat{s}(x)$", box=(X6, X6 + W6), fontsize=FS_B + 1)
text(X6 + W6 / 2, YB + 6.6, "conformal", box=(X6, X6 + W6), color=MUTED)
text(X6 + W6 / 2, YB + 3.0, "interval", box=(X6, X6 + W6), color=MUTED)

# ---------------------------------------- arrows between the stages
yF, yB = Y3 + H3 / 2 - 2.0, YB + 21.5 + 4.0
for x, y, k in (
    (X1 + W1, yB + 14, "prior"),
    (X2 + W2, yF, "sample"),
    (X2 + W2, YB + 27.5, "sample"),
    (X3 + WB, yB - 5, "bank"),
    (X4 + WA, yB - 5, "anchor"),
    (X3 + W3, yF, "features"),
    (X5 + W5, yB + 6, "corr"),
):
    arrow((x + 0.4, y), (x + GAP - 0.4, y), PAL[k])
# the known target supervises the correction (training only)
yS, xa, xb = 84.4, X1 + W1 / 2, X5 + W5 / 2
dash = dict(color=PAL["prior"], lw=2.6, ls=(0, (4, 2.6)), zorder=5)
t = text(
    (xa + xb) / 2,
    yS,
    "training only: the known θ of each synthetic population supervises the correction",
    fontsize=FS_B,
    color=PAL["prior"],
)
wt = t.get_window_extent(REN).width / fig.dpi * 10 / 2 + 1.6
ax.plot([xa, xa, (xa + xb) / 2 - wt], [YT + 0.4, yS, yS], **dash)
ax.plot([(xa + xb) / 2 + wt, xb, xb], [yS, yS, YT + 2.4], **dash)
arrow((xb, YT + 2.6), (xb, YT + 0.4), PAL["prior"], lw=2.6, ms=24)

# ---------------------------------------- estimand
rbox(X1, 2.6, X6 + W6 - X1, 9.6, fc="#FAF8F4", ec="#CFCBC3", lw=1.5, zorder=2)
text(X1 + 2.4, 7.3, r"estimand  $\theta$", ha="left", fontsize=FS_B, fontweight="semibold", color=PAL["out"])
x = chips(
    X1 + 20.6,
    7.4,
    [
        r"log effective rank or log $d_{90}$ of the centered covariance $\Sigma$",
        "log Vendi score of unit-norm rows, uncentered",
    ],
    "out",
    gap=2.4,
    pad=2.3,
    h=5.6,
    fs=FS_B,
)
INSIDE.append((None, X1, X6 + W6, x))

for it in INSIDE:  # every name has to stay inside its box
    if it[0] is None:
        over = it[3] - (it[2] - 0.9)
        name = "row"
    else:
        b = it[0].get_window_extent(REN)
        over = max(it[1] + 0.45 - b.x0 / fig.dpi * 10, b.x1 / fig.dpi * 10 - it[2] + 0.45)
        name = it[0].get_text()
    if over > 0:
        print(f"too wide by {over / 10:.2f} in: {name}")
if __name__ == "__main__":
    out = os.environ.get("SPEC_FIG", "figures")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "Fig1_method_SpecPFN.png"), dpi=300)

"""Standalone method figure for Spec-PFN (no results, no experimental settings). White background, one panel."""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib.colors import to_rgb, LinearSegmentedColormap

plt.rcParams.update({"font.family": "Inter", "mathtext.fontset": "custom", "mathtext.rm": "Inter", "mathtext.it": "Inter:italic",
                     "mathtext.bf": "Inter:bold", "savefig.facecolor": "white", "figure.facecolor": "white"})
INK, MUTED = "#0F172A", "#475569"
PAL = {"prior": "#4F46E5", "sample": "#0284C7", "token": "#0F766E", "bank": "#B45309", "anchor": "#BE123C", "corr": "#6D28D9", "out": "#047857"}
FS_T, FS_B, FS_S = 19, 17, 16          # title, body, chip text


def mix(c, w, t):
    c, w = np.array(to_rgb(c)), np.array(to_rgb(w))
    return tuple(w + (c - w) * t)


def card(ax, x, y, w, h, key, r=1.6, z=1, dashed=False):
    dark = PAL[key]
    for k, a in enumerate((0.05, 0.04, 0.03)):                      # soft drop shadow
        d = 0.35 + 0.35 * k
        ax.add_patch(FancyBboxPatch((x + d * 0.6, y - d), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=INK, ec="none", alpha=a, zorder=z))
    box = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="none", ec=mix(dark, "white", 0.35), lw=1.4, zorder=z + 2)
    ax.add_patch(box)
    cm = LinearSegmentedColormap.from_list("g", [mix(dark, "white", 0.03), mix(dark, "white", 0.17)])
    im = ax.imshow(np.linspace(0, 1, 256)[:, None], extent=(x, x + w, y + h, y), cmap=cm, aspect="auto", zorder=z + 1, interpolation="bicubic")
    im.set_clip_path(box)
    strip = FancyBboxPatch((x, y + h - 1.0), w, 1.0, boxstyle="round,pad=0,rounding_size=0.5", fc=dark, ec="none", zorder=z + 3, alpha=0.92)
    ax.add_patch(strip)
    return dark


def head(ax, x, y, w, h, num, text, color):
    ax.add_patch(Circle((x + 2.9, y + h - 4.4), 1.9, fc=color, ec="white", lw=2, zorder=20))
    ax.text(x + 2.9, y + h - 4.45, num, ha="center", va="center", color="white", fontsize=FS_S, fontweight="bold", zorder=21)
    ax.text(x + 5.4, y + h - 4.4, text, ha="left", va="center", fontsize=FS_T, fontweight="semibold", color=color, zorder=22)


def chip(ax, x, y, s, key, w, fs=FS_S, h=3.6):
    dark = PAL[key]
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc="white", ec=mix(dark, "white", 0.5), lw=1.2, zorder=10))
    ax.text(x + w / 2, y - 0.1, s, ha="center", va="center", fontsize=fs, color=INK, zorder=11)


def chip_row(ax, x, y, items, key, fs=FS_S, gap=0.5, k=0.93):
    for s in items:
        w = k * len(s) * fs / 15 + 2.4
        chip(ax, x, y, s, key, w, fs)
        x += w + gap


def arrow(ax, p0, p1, color=MUTED, lw=2.6, ls="-", rad=0.0, ms=24, z=15):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def inset(ax, x, y, w, h):
    a = ax.inset_axes([x, y, w, h], transform=ax.transData, zorder=12)
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    a.patch.set_alpha(0)
    return a


fig = plt.figure(figsize=(16, 7.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 160); ax.set_ylim(0, 74); ax.axis("off")
YB, YT = 13.5, 67.0                                   # bottom and top of the main row

# ---------------------------------------------------------------- 1. population prior
X1, W1 = 1.2, 33.0
c = card(ax, X1, YB, W1, YT - YB, "prior")
head(ax, X1, YB, W1, YT - YB, "1", "Population prior", c)
ax.text(X1 + 1.8, YT - 9.8, "spectrum families", fontsize=FS_S, color=MUTED, va="center")
i = np.arange(1, 41)
curves = [i ** -1.2, np.r_[np.full(4, 4.0), np.full(36, 0.6)], np.repeat([1.0, 0.45, 0.12, 0.04], 10), 0.85 + 0.15 * np.exp(-i / 30)]
for k, cv in enumerate(curves):
    a = inset(ax, X1 + 1.8 + k * 7.5, YT - 20.4, 6.9, 8.2)
    a.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0,rounding_size=0.12", transform=a.transAxes, fc="white", ec=mix(c, "white", 0.55), lw=1))
    xs = np.linspace(0.14, 0.88, 40)
    a.plot(xs, 0.14 + 0.7 * cv / cv.max(), color=c, lw=2.4, solid_capstyle="round")
    a.fill_between(xs, 0.14, 0.14 + 0.7 * cv / cv.max(), color=c, alpha=0.13, lw=0)
    a.set_xlim(0, 1); a.set_ylim(0, 1)
ax.text(X1 + 1.8, YT - 24.2, "data generators", fontsize=FS_S, color=MUTED, va="center")
gens = [["Gaussian", "heavy-tailed"], ["clusters", "ReLU features"], ["deep networks", "convolutional"], ["tabular", "binary factor"]]
for r_, row in enumerate(gens):
    for q, g in enumerate(row):
        chip(ax, X1 + 1.8 + q * 15.3, YT - 28.9 - r_ * 4.55, g, "prior", w=15.0, fs=FS_S)
ax.add_patch(FancyBboxPatch((X1 + 1.8, YB + 1.6), W1 - 3.6, 5.2, boxstyle="round,pad=0,rounding_size=1.6", fc=c, ec="none", zorder=10))
ax.text(X1 + W1 / 2, YB + 4.2, r"known target  $\theta(\Sigma)$", ha="center", va="center", fontsize=FS_B, color="white", zorder=11, fontweight="semibold")

# ---------------------------------------------------------------- 2. small sample (+ deployment input)
X2, W2, Y2 = 38.2, 17.5, 30.0
c = card(ax, X2, Y2, W2, YT - Y2, "sample")
head(ax, X2, Y2, W2, YT - Y2, "2", "Sample", c)
a = inset(ax, X2 + 3.6, Y2 + 7.0, 12.4, 18.0)
rng = np.random.default_rng(4)
M = rng.standard_normal((7, 18)) @ np.diag(np.linspace(1.6, 0.4, 18)) + 0.6 * np.outer(rng.standard_normal(7), rng.standard_normal(18))
a.imshow(M, cmap=LinearSegmentedColormap.from_list("s", ["#E0F2FE", "#38BDF8", "#075985"]), aspect="auto", extent=(0, 18, 0, 7))
for k in range(8):
    a.axhline(k, color="white", lw=1.2)
for k in range(19):
    a.axvline(k, color="white", lw=1.2)
a.set_xlim(-0.2, 18.2); a.set_ylim(-0.2, 7.2)
ax.annotate("", xy=(X2 + 3.6, Y2 + 5.6), xytext=(X2 + 16.0, Y2 + 5.6), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.6), zorder=13)
ax.text(X2 + 9.8, Y2 + 3.3, r"$p$ units", ha="center", va="center", fontsize=FS_S, color=INK)
ax.annotate("", xy=(X2 + 2.3, Y2 + 7.0), xytext=(X2 + 2.3, Y2 + 25.0), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.6), zorder=13)
ax.text(X2 + 1.1, Y2 + 16.0, r"$n$", ha="center", va="center", fontsize=FS_B, color=INK)
ax.text(X2 + W2 / 2, Y2 + 28.6, r"$n \times p$", ha="center", va="center", fontsize=FS_B, color=c, fontweight="semibold")
XD, YD, WD, HD = X2, YB, W2, 13.6
ax.add_patch(FancyBboxPatch((XD, YD), WD, HD, boxstyle="round,pad=0,rounding_size=1.6", fc="white", ec=mix(PAL["sample"], "white", 0.35), lw=1.6, ls=(0, (4, 3)), zorder=3))
for k, (hh, xx) in enumerate([(7.0, 2.0), (5.4, 5.5), (3.9, 9.0)]):
    ax.add_patch(FancyBboxPatch((XD + xx, YD + 8.6 - hh / 2), 2.5, hh, boxstyle="round,pad=0,rounding_size=0.6", fc=mix(PAL["sample"], "white", 0.25 + 0.2 * k), ec="none", zorder=4))
ax.add_patch(FancyBboxPatch((XD + 12.4, YD + 4.8), 3.4, 7.6, boxstyle="round,pad=0,rounding_size=0.6", fc=PAL["sample"], ec="none", zorder=4))
ax.text(XD + 14.1, YD + 8.6, "z", ha="center", va="center", color="white", fontsize=FS_S, fontweight="bold", zorder=5)
ax.text(XD + WD / 2, YD + 2.2, "a representation", ha="center", va="center", fontsize=FS_S, color=MUTED, zorder=5)
arrow(ax, (XD + WD / 2, YD + HD + 0.2), (X2 + W2 / 2, Y2 - 0.2), color=PAL["sample"], lw=2.4, ms=20)

# ---------------------------------------------------------------- 3. invariant spectral features
X3, W3 = 59.0, 41.0
Y3a = 42.0
c = card(ax, X3, Y3a, W3, YT - Y3a, "token")
head(ax, X3, Y3a, W3, YT - Y3a, "3", "Invariant spectral features", c)
a = inset(ax, X3 + 1.8, Y3a + 1.6, 12.0, 15.0)
ev = np.array([6.0, 3.2, 2.1, 1.5, 1.1, 0.85, 0.66, 0.5, 0.4, 0.31, 0.24, 0.18])
a.bar(np.arange(12), ev, color=[mix(c, "white", 0.95 - 0.05 * k) for k in range(12)], width=0.72)
a.text(11.6, 5.6, r"sample $\hat\lambda$", ha="right", va="center", fontsize=FS_S, color=MUTED)
a.set_xlim(-0.8, 11.8); a.set_ylim(0, 6.6)
for k, t in enumerate(["eigenvalue quantiles", "leading shares", "U-statistic moments", "marginal statistics"]):
    chip(ax, X3 + 15.2, Y3a + 16.3 - k * 4.35, t, "token", w=24.0)

# ---------------------------------------------------------------- 4. classical estimator bank
Y3b, H3b = YB, 26.0
c = card(ax, X3, Y3b, W3, H3b, "bank")
head(ax, X3, Y3b, W3, H3b, "4", "Classical estimator bank", c)
chip_row(ax, X3 + 1.8, Y3b + H3b - 9.8, ["plug-in", "Ledoit–Wolf", "OAS", "CV-PCA"], "bank")
chip_row(ax, X3 + 1.8, Y3b + H3b - 14.3, ["nonlinear shrinkage", "Kong–Valiant"], "bank")
chip_row(ax, X3 + 1.8, Y3b + H3b - 18.8, ["jackknife", "Richardson extrapolation"], "bank")
a = inset(ax, X3 + 1.8, Y3b + 0.9, 37.0, 3.8)
xs = np.array([0.585, 0.75, 0.915])
a.plot(xs, [0.5] * 3, color=mix(c, "white", 0.5), lw=2.2, zorder=1)
for xx, lab in zip(xs, [r"$n$", r"$n/2$", r"$n/4$"]):
    a.scatter([xx], [0.5], s=110, color=c, zorder=3, edgecolor="white", lw=1.5)
    a.text(xx + 0.022, 0.5, lab, ha="left", va="center", fontsize=FS_S, color=INK)
a.text(0.0, 0.5, "subsampling curve", ha="left", va="center", fontsize=FS_S, color=MUTED)
a.set_xlim(0, 1.04); a.set_ylim(0, 1)

# ---------------------------------------------------------------- 5. robust anchor
X4, W4, H4 = 103.5, 15.5, 34.0
c = card(ax, X4, YB, W4, H4, "anchor")
head(ax, X4, YB, W4, H4, "5", "Anchor", c)
a = inset(ax, X4 + 1.6, YB + 10.6, 12.3, 15.6)
vals = np.array([0.15, 0.32, 0.38, 0.47, 0.55, 0.60, 0.68, 0.86])
sel = [3, 4, 6]
med = np.median(vals[sel])
a.axvline(med, color=mix(c, "white", 0.55), lw=2.2, ls=(0, (3, 2)))
for k, v in enumerate(vals):
    yy = 0.05 + k * 0.125
    on = k in sel
    a.scatter([v], [yy], s=150 if on else 85, color=c if on else "white", edgecolor=c if on else mix(c, "white", 0.45), lw=1.8, zorder=3)
a.set_xlim(0.05, 0.95); a.set_ylim(-0.04, 1.0)
ax.text(X4 + W4 / 2, YB + 7.0, r"$m$ = median", ha="center", va="center", fontsize=FS_S, color=INK, fontweight="semibold")
ax.text(X4 + W4 / 2, YB + 3.2, "of 3 estimates", ha="center", va="center", fontsize=FS_S, color=MUTED)

# ---------------------------------------------------------------- 6. boosted correction
X5, W5 = 122.5, 18.5
c = card(ax, X5, YB, W5, YT - YB, "corr")
head(ax, X5, YB, W5, YT - YB, "6", "Correction", c)


def tree(a, x0, y0, s, col):
    pts = {0: (x0, y0), 1: (x0 - s, y0 - s), 2: (x0 + s, y0 - s), 3: (x0 - 1.5 * s, y0 - 2 * s), 4: (x0 - 0.5 * s, y0 - 2 * s),
           5: (x0 + 0.5 * s, y0 - 2 * s), 6: (x0 + 1.5 * s, y0 - 2 * s)}
    for p, q in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]:
        a.plot(*zip(pts[p], pts[q]), color=mix(col, "white", 0.55), lw=2.0, zorder=1)
    for k, (xx, yy) in pts.items():
        a.scatter([xx], [yy], s=80 if k > 2 else 110, color=mix(col, "white", 1.0 if k <= 2 else 0.6), edgecolor=col, lw=1.4, zorder=2)


a = inset(ax, X5 + 1.2, YB + 15.0, 16.0, 23.5)
for k, (x0, y0) in enumerate([(0.32, 0.96), (0.68, 0.64), (0.32, 0.32)]):
    tree(a, x0, y0, 0.12, mix(c, "#1E1B4B", 1.0 - 0.15 * k))
for yy in (0.76, 0.44):
    a.text(0.2 if yy == 0.44 else 0.8, yy, "+", fontsize=28, color=c, ha="center", va="center", fontweight="bold")
a.set_xlim(0, 1); a.set_ylim(0.0, 1.05)
ax.text(X5 + W5 / 2, YT - 9.8, "gradient-boosted", ha="center", va="center", fontsize=FS_S, color=MUTED)
ax.text(X5 + W5 / 2, YT - 13.2, "trees, one per prior", ha="center", va="center", fontsize=FS_S, color=MUTED)
ax.text(X5 + W5 / 2, YB + 10.4, r"$\Delta = f\,(\mathrm{features},$", ha="center", va="center", fontsize=FS_B, color=INK)
ax.text(X5 + W5 / 2, YB + 5.8, r"$\mathrm{estimates} - m)$", ha="center", va="center", fontsize=FS_B, color=INK)

# ---------------------------------------------------------------- 7. estimate with conformal interval
X6, W6 = 144.0, 15.2
c = card(ax, X6, YB, W6, YT - YB, "out")
head(ax, X6, YB, W6, YT - YB, "7", "Output", c)
a = inset(ax, X6 + 1.4, YB + 22.5, 12.4, 15.0)
xx = np.linspace(-3, 3, 200)
inn = (xx > -1.64) & (xx < 1.64)
a.fill_between(xx, 0, np.exp(-xx ** 2 / 2), color=mix(c, "white", 0.22), lw=0)
a.fill_between(xx[inn], 0, np.exp(-xx[inn] ** 2 / 2), color=mix(c, "white", 0.5), lw=0)
a.plot([0, 0], [0, 1.0], color=c, lw=3)
a.scatter([0], [1.0], s=120, color=c, edgecolor="white", lw=1.6, zorder=3)
a.annotate("", xy=(-1.64, -0.13), xytext=(1.64, -0.13), arrowprops=dict(arrowstyle="|-|", color=c, lw=2.2, mutation_scale=8), annotation_clip=False)
a.set_xlim(-3, 3); a.set_ylim(-0.22, 1.15)
ax.text(X6 + W6 / 2, YT - 9.8, "averaged", ha="center", va="center", fontsize=FS_S, color=MUTED)
ax.text(X6 + W6 / 2, YB + 16.2, r"$\hat{\theta} = \overline{m + \Delta}$", ha="center", va="center", fontsize=FS_B + 1, color=INK)
ax.text(X6 + W6 / 2, YB + 11.0, r"$\pm\, q\,\hat{s}(x)$", ha="center", va="center", fontsize=FS_B, color=INK)
ax.text(X6 + W6 / 2, YB + 5.2, "conformal\ninterval", ha="center", va="center", fontsize=FS_S, color=MUTED, linespacing=1.15)

# ---------------------------------------------------------------- flow arrows
arrow(ax, (X1 + W1 + 0.3, Y2 + 20.0), (X2 - 0.4, Y2 + 20.0), color=PAL["prior"])
arrow(ax, (X2 + W2 + 0.3, Y3a + 12.5), (X3 - 0.4, Y3a + 12.5), color=PAL["sample"])      # straight: features
arrow(ax, (X2 + W2 + 0.3, Y2 + 4.5), (X3 - 0.4, Y2 + 4.5), color=PAL["sample"])              # straight: estimator bank
arrow(ax, (X3 + W3 + 0.3, YB + 14.5), (X4 - 0.4, YB + 14.5), color=PAL["bank"])
arrow(ax, (X4 + W4 + 0.3, YB + 14.5), (X5 - 0.4, YB + 14.5), color=PAL["anchor"])
arrow(ax, (X3 + W3 + 0.3, Y3a + 12.5), (X5 - 0.4, Y3a + 12.5), color=PAL["token"])
arrow(ax, (X5 + W5 + 0.3, YB + 30.0), (X6 - 0.4, YB + 30.0), color=PAL["corr"])
# supervision path (training only): known target -> correction
yS = 71.0
ax.plot([X1 + W1 / 2, X1 + W1 / 2], [YT + 0.3, yS], color=PAL["prior"], lw=2.2, ls=(0, (4, 3)), zorder=5)
ax.plot([X1 + W1 / 2, X5 + W5 / 2], [yS, yS], color=PAL["prior"], lw=2.2, ls=(0, (4, 3)), zorder=5)
arrow(ax, (X5 + W5 / 2, yS), (X5 + W5 / 2, YT + 0.4), color=PAL["prior"], lw=2.2, ls=(0, (4, 3)), ms=20)
ax.text((X1 + W1 / 2 + X5 + W5 / 2) / 2, yS, "  training only: the known θ of each synthetic population supervises the correction  ", ha="center", va="center",
        fontsize=FS_S, color=PAL["prior"], bbox=dict(fc="white", ec="none", pad=0.2), zorder=6)

# ---------------------------------------------------------------- bottom band: estimands
ax.add_patch(FancyBboxPatch((X3, 1.2), X6 + W6 - X3, 9.0, boxstyle="round,pad=0,rounding_size=1.6", fc="#F8FAFC", ec="#CBD5E1", lw=1.2, zorder=2))
ax.text(X3 + 2.0, 5.7, "estimand", fontsize=FS_S, color=MUTED, va="center", fontweight="semibold")
chip(ax, X3 + 14.0, 5.7, "centered covariance Σ", "out", w=27.0)
chip(ax, X3 + 43.0, 5.7, "unit-norm rows, uncentered (Vendi)", "out", w=40.5)

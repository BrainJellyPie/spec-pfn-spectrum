"""Supplementary Tables 1 to 22 and Table 1 of the paper as plain text, from results/figure_data.json. Output:
results/tables.txt
"""

import json

import numpy as np

import specpfn_lib as S
from evaluation import CLASSICAL, METHODS, SIZES, SP

FD = json.load(open(S.RESULTS + "/figure_data.json"))
ER, D90 = S.FUN
NUMBERS, FACTORS, LINES = [str(n) for n in SIZES], ("1.05-1.22", "1.22-1.65", ">1.65", "all"), []
FAMILIES = {
    "gauss": "Gaussian",
    "t5": "Student-t",
    "elliptical": "Elliptical",
    "sparse": "Sparse",
    "cluster": "Clusters",
    "relu": "ReLU features",
    "binfactor": "Binary factor",
    "deepnet": "Deep networks",
    "conv": "Convolutional features",
    "tabular": "Tabular",
}
SHORT = [
    SP,
    "Plug-in",
    "Kong-Valiant",
    "Reciprocal extrapolation",
    "Richardson extrapolation",
    "Simulation-based inversion",
]
ABBREVIATION = {
    "Reciprocal extrapolation": "Reciprocal",
    "Richardson extrapolation": "Richardson",
    "Simulation-based inversion": "Sim. inversion",
    "Nonlinear shrinkage": "Nonlinear shr.",
    "Half-sample jackknife": "Jackknife",
    "Cross-validated PCA": "CV-PCA",
    "Bootstrap bias correction": "Bootstrap",
}
f3, f1 = (lambda v: "--" if v is None else f"{v:.3f}"), (lambda v: "--" if v is None else f"{v:.1f}")
interval = lambda v, f=f1: f"{f(v[0])} to {f(v[1])}"
short = lambda ms: [ABBREVIATION.get(m, m) for m in ms]


def table(title, columns, rows):
    """aligned text table; a row with a single entry is a heading inside the table."""
    rows = [[str(c) for c in r] for r in rows]
    full = [list(map(str, columns))] + [r + [""] * (len(columns) - len(r)) for r in rows if len(r) > 1]
    widths = [max(len(r[k]) for r in full) for k in range(len(columns))]
    line = lambda r: "  ".join([r[0].ljust(widths[0])] + [c.rjust(w) for c, w in zip(r[1:], widths[1:])]).rstrip()
    LINES.extend([title, line(full[0]), "-" * len(line(full[0]))])
    LINES.extend(r[0] if len(r) == 1 else line(r + [""] * (len(columns) - len(r))) for r in rows)
    LINES.append("")


def strongest(errors):
    """RMSE and name of the most accurate classical estimator."""
    m = min((k for k in errors if k in CLASSICAL and errors[k] is not None), key=errors.get)
    return f"{errors[m]:.3f} ({m})"


by_error = lambda errors: [SP] + sorted(CLASSICAL, key=lambda m: errors[m])
real = {fn: FD["real"][fn] for fn in S.FUN}
order = by_error({m: real[ER]["rmse"][m]["all"] for m in CLASSICAL})

# ---------------------------------------- accuracy
table(
    "Table 1. RMSE on the 32 real populations, 50 to 400 items",
    ["Method"] + [f"{fn}, {p}" for fn in S.FUN for p in ("all", "dev", "test")],
    [[m] + [f3(real[fn]["rmse"][m][p]) for fn in S.FUN for p in ("all", "dev", "test")] for m in order],
)

syn = FD["synthetic"]
cells = lambda e: [f3(e[SP]), strongest(e), f3(e["Plug-in"])]
table(
    "Supplementary Table 1. RMSE on the synthetic test examples by population family",
    ["Family"] + [f"{fn}, {c}" for fn in S.FUN for c in ("Spec-PFN", "best classical", "plug-in")],
    [[name] + [c for fn in S.FUN for c in cells(syn[fn]["by_family"][k])] for k, name in FAMILIES.items()]
    + [["All families"] + [c for fn in S.FUN for c in cells(syn[fn]["all"])]],
)

P = FD["population_values"]["populations"]
table(
    "Supplementary Table 2. Real populations",
    ["Population", "Set", "Items", "Units", "Effective rank", "d90"],
    [
        [q, v["set"], v["N"], v["p"], f1(np.exp(v["log_effective_rank"])), round(np.exp(v["log_d90"]))]
        for q, v in sorted(P.items(), key=lambda t: (t[1]["set"], t[1]["modality"], t[0]))
    ],
)
r = FD["population_values"]["summary"]
LINES[-1:] = [
    f"Participation ratio divided by effective rank: {interval(r['participation_ratio_to_effective_rank'], lambda v: f'{v:.2f}')}; pairs ordered differently: {100 * r['pairs_ordered_differently']:.1f}%",
    "",
]

rows = []
for j, fn in enumerate(S.FUN):
    e, best = real[fn]["rmse_extrapolated"], real[fn]["strongest"]
    shift = np.abs([v["extrapolated"][j] - v[("log_effective_rank", "log_d90")[j]] for v in P.values()])
    rows.append(
        [
            fn,
            f3(shift.max()),
            f3(np.median(shift)),
            f3(real[fn]["rmse"][SP]["all"]),
            f3(e[SP]),
            f3(real[fn]["rmse"][best]["all"]),
            f"{e[best]:.3f} ({best})",
        ]
    )
table(
    "Supplementary Table 3. Target values of finite populations",
    [
        "Quantity",
        "Maximum shift",
        "Median shift",
        "Spec-PFN, finite",
        "Spec-PFN, extrapolated",
        "Strongest, finite",
        "Strongest, extrapolated",
    ],
    rows,
)

rows = []
for fn in S.FUN:
    rows += [[fn]] + [[m] + [f3(real[fn]["rmse_by_n"][m].get(n)) for n in ("25", *NUMBERS, "800")] for m in order]
table("Supplementary Table 4. RMSE on the 32 real populations by sample size", ["Method", "25", *NUMBERS, "800"], rows)

ms = [
    SP,
    "Spec-PFN (mixed-prior model)",
    "Spec-PFN (closed-form model)",
    "Reciprocal extrapolation",
    "Half-sample jackknife",
    "Richardson extrapolation",
    "OAS",
    "Plug-in",
    "Kong-Valiant",
]
table(
    "Supplementary Table 5. RMSE for samples of 1,600 items",
    ["Method", *S.FUN],
    [[m] + [f3(FD["large_samples"][fn][m]) for fn in S.FUN] for m in ms],
)

if "quest" in FD:
    Q, ms = FD["quest"], [
        SP,
        "QuEST function",
        "Reciprocal extrapolation",
        "Simulation-based inversion",
        "Nonlinear shrinkage",
        "Kong-Valiant",
        "Plug-in",
    ]
    table(
        f"Supplementary Table 6. Comparison with the QuEST function, {Q[ER]['samples']} samples",
        ["Method"] + [f"{fn}, {p}" for fn in S.FUN for p in ("all", "dev", "test")],
        [[m] + [f3(Q[fn]["rmse"][m][p]) for fn in S.FUN for p in ("all", "dev", "test")] for m in ms],
    )

rows = []
for fn in S.FUN:
    I = FD["ideal_shrinkage"][fn]
    rows += [[fn]] + [
        [m] + [f(I[k][m][q]) for k in ("all", "p <= n", "p > n") for q, f in enumerate((f3, f3, f1))]
        for m in ("Ideal", "Nonlinear shrinkage", "Plug-in", SP)
    ]
table(
    "Supplementary Table 7. Ideal nonlinear shrinkage",
    ["Estimate"] + [f"{k}, {c}" for k in ("all", "p<=n", "p>n") for c in ("RMSE", "bias", "above (%)")],
    rows,
)

# ---------------------------------------- groups of samples, populations, combinations
rows = []
for fn in S.FUN:
    rows += [[fn]] + [
        [
            f"p/n {g}",
            v["samples"],
            f3(v[SP]),
            strongest(v),
            f3(v["Reciprocal extrapolation"]),
            f3(v["anchor"]),
            f3(v["Plug-in"]),
        ]
        for g, v in real[fn]["by_ratio"].items()
    ]
table(
    "Supplementary Table 8a. RMSE by ratio of units to items",
    ["Group", "Samples", "Spec-PFN", "Best classical", "Reciprocal", "Anchor", "Plug-in"],
    rows,
)
refs = ("Kong-Valiant", "Reciprocal extrapolation", "most accurate")
table(
    "Supplementary Table 8b. RMSE of Spec-PFN relative to classical estimators for each population: median ratio (populations with a lower RMSE)",
    ["Quantity", *refs],
    [
        [fn]
        + [
            f"{real[fn]['per_population_ratio'][k][0]:.2f} ({real[fn]['per_population_ratio'][k][1]} of 32)"
            for k in refs
        ]
        for fn in S.FUN
    ],
)
count = {fn: list(real[fn]["most_accurate"].values()) for fn in S.FUN}
table(
    "Supplementary Table 8c. Populations on which each classical estimator is the most accurate",
    ["Estimator", *S.FUN],
    [[m] + [count[fn].count(m) for fn in S.FUN] for m in CLASSICAL],
)
CB, CM = FD["combinations"], FD["comparisons"]
rows = [[name.capitalize()] + [f3(CB[fn][name]) for fn in S.FUN] for name in CB[ER]]
rows += [
    [name.capitalize()] + [f3(CM[f"combination|{fn}"][name][0]) for fn in S.FUN]
    for name in ("median of three", "mean of two")
]
rows += [
    ["Ideal choice"] + [f3(real[fn]["ideal_choice"]) for fn in S.FUN],
    [SP] + [f3(real[fn]["rmse"][SP]["all"]) for fn in S.FUN],
]
table("Supplementary Table 8d. Simple combinations of the classical estimates", ["Combination", *S.FUN], rows)
table(
    "Supplementary Table 8e. Ratio to the strongest classical estimator with 95% confidence intervals",
    ["Quantity", "Populations", "Ratio", "Strongest estimator fixed", "Strongest estimator chosen anew"],
    [
        [
            fn,
            p,
            f"{v['ratio']:.2f}",
            interval(v["ci_fixed"], lambda x: f"{x:.2f}"),
            interval(v["ci_reselected"], lambda x: f"{x:.2f}"),
        ]
        for fn in S.FUN
        for p in ("all", "dev", "test")
        for v in [CM[f"ratio|{fn}|{p}"]]
    ],
)

# ---------------------------------------- ordering of representations and intervals for a ratio
rows = []
for fn in S.FUN:
    rows.append([fn])
    for mode in ("equal", "different"):
        for k in FACTORS:
            o = CM[f"ordering|{fn}|{mode}|{k}"]
            rows.append([f"{mode} n, {k}", o["pairs"]] + [f1(o["acc"][m]) for m in METHODS])
            if k == FACTORS[0]:
                rows += [
                    ["   95% CI", ""] + [interval(o["ci"][m]) for m in METHODS],
                    ["   advantage of Spec-PFN", "", ""] + [interval(o["gain_ci"][m]) for m in CLASSICAL],
                    ["   test populations", o["test_only"]["pairs"]] + [f1(o["test_only"]["acc"][m]) for m in METHODS],
                ]
                rows += [
                    [f"   n = {n}", o["pairs"]] + [f1(v[m]) for m in METHODS] for n, v in o.get("by_n", {}).items()
                ]
                if mode == "different":
                    rows.append(["   larger sample reduced", "", "", f1(CM[f"common|{fn}|{k}"])])
table(
    "Supplementary Table 9. Pairs of real populations ordered correctly (%)", ["Pairs", "Number", *short(METHODS)], rows
)
keys = [SP, "constant"] + CLASSICAL
table(
    "Supplementary Table 10. Width, interval score and coverage (%) of 90% intervals",
    ["Estimator"] + [f"{fn}, {c}" for fn in S.FUN for c in ("width", "score", "coverage")],
    [
        ["Spec-PFN, constant width" if m == "constant" else m]
        + [f(CM[f"interval|{fn}|{m}"][c]) for fn in S.FUN for c, f in (("width", f3), ("score", f3), ("coverage", f1))]
        for m in keys
    ],
)
sides = [(fn, mode) for fn in S.FUN for mode in ("equal", "different")]
rows = [
    [k] + [c for fn, mode in sides for v in [CM[f"calls|{fn}|{mode}|{k}"]] for c in (f1(v["called"]), f1(v["correct"]))]
    for k in ("<1.05", *FACTORS[:3])
]
rows += [
    ["Coverage"] + [c for fn, mode in sides for c in (f1(CM[f"pair_interval|{fn}|{mode}"]["coverage"]), "")],
    ["Median width"] + [c for fn, mode in sides for c in (f3(CM[f"pair_interval|{fn}|{mode}"]["width"]), "")],
]
table(
    "Supplementary Table 10, continued. Pairs called different and calls with the correct order (%)",
    ["Factor"] + [f"{fn}, {mode} n, {c}" for fn, mode in sides for c in ("called", "correct")],
    rows,
)

# ---------------------------------------- layers of seven networks
L, nets, rows = FD["layers"], sorted(k for k in FD["layers"][ER]["rmse"] if k != "all"), []
for fn in S.FUN:
    o = L[fn]
    rows += [[fn]] + [[m] + [f3(o["rmse"][k][m]) for k in ["all"] + nets] for m in by_error(o["rmse"]["all"])]
    rows += [
        ["Coverage (%)"] + [f1(o["coverage"][k]) for k in ["all"] + nets],
        ["Coverage, same network (%)"] + [f1(o["coverage_same_network"][k]) for k in ["all"] + nets],
    ]
    rows.append(
        [
            f"Ratio to {o['strongest']}: {o['ratio']:.2f} ({interval(o['ratio_ci'], lambda v: f'{v:.2f}')}); {o['other_networks']['layers']} layers of the other networks: "
            + ", ".join(f"{m} {o['other_networks']['rmse'][m]:.3f}" for m in (SP, "Reciprocal extrapolation"))
        ]
    )
table(f"Supplementary Table 11. RMSE on {L[ER]['layers']} layers of seven networks", ["Method", "All", *nets], rows)
X, rows = FD["extended"], []
for name, label in (
    ("extended", "Extended prior, nine estimates"),
    ("extended_eight", "Extended prior, eight estimates"),
):
    if name in X:
        rows.append(
            [label] + [f3(X[name][g][fn]) for fn in S.FUN for g in ("real", "layers", "classes", "wide", "neural")]
        )
original = lambda fn: [
    real[fn]["rmse"][SP]["all"],
    L[fn]["rmse"]["all"]["original models"],
    FD["classes"][fn]["rmse"]["original models"],
] + [FD[g][fn]["rmse"]["original models"][0] for g in ("wide", "neural")]
rows.append(["Original prior, eight estimates"] + [f3(v) for fn in S.FUN for v in original(fn)])
table(
    "Supplementary Table 11, continued. RMSE by prior and estimator bank",
    ["Prior"] + [f"{fn}, {g}" for fn in S.FUN for g in ("32 populations", "layers", "classes", "wide", "neural")],
    rows,
)

rows = []
for fn in S.FUN:
    rows.append([fn])
    for mode in ("equal", "different"):
        for k in ("1.05-1.22", "1.22-1.65", "all"):
            for where in ("any", "within") if k == "1.05-1.22" else ("any",):
                o = L[fn]["ordering"][f"{mode}|{k}|{where}"]
                rows.append(
                    [f"{mode} n, {k}" if where == "any" else "   same network", o["pairs"]]
                    + [f1(o["acc"][m]) for m in SHORT]
                )
    rows.append(["   larger sample reduced", "", "", f1(L[fn]["common"]["1.05-1.22"])])
table("Supplementary Table 12. Pairs of layers ordered correctly (%)", ["Pairs", "Number", *short(SHORT)], rows)
rows = [
    [f"{fn}, {mode} n", f1(v["coverage"]), f3(v["width"])]
    + [c for k in ("<1.05", *FACTORS[:3]) for c in (f1(v[k]["called"]), f1(v[k]["correct"]))]
    for fn, mode in sides
    for v in [L[fn]["ratio_intervals"][mode]]
]
table(
    "Supplementary Table 12, continued. Intervals for the ratio of two layers",
    ["Quantity", "Coverage (%)", "Width"]
    + [f"{k}, {c}" for k in ("<1.05", *FACTORS[:3]) for c in ("called", "correct")],
    rows,
)

# ---------------------------------------- sample efficiency and coverage
SE, rows = FD["sample_efficiency"], []
for m in (
    "Plug-in",
    "Nonlinear shrinkage",
    "Ledoit-Wolf",
    "Kong-Valiant",
    "Reciprocal extrapolation",
    "Richardson extrapolation",
):
    row = [m]
    for n0 in ("50", "100", "200"):
        v = np.array([SE[q][n0][m] for q in SE if n0 in SE[q]], float)
        a, b, c = np.quantile(v[:, 0] / int(n0), (0.5, 0.25, 0.75))
        row += [f"{a:.1f} ({b:.1f} to {c:.1f})", int(v[:, 1].sum())]
    rows.append(row)
table(
    "Supplementary Table 13. Items needed to reach the RMSE of Spec-PFN at n0, divided by n0",
    ["Estimator"] + [c for n0 in (50, 100, 200) for c in (f"n0 = {n0}", "not reached")],
    rows,
)

rows, levels = [], [str(v) for v in FD["coverage"][ER]["synthetic"]]
for fn in S.FUN:
    v = FD["coverage"][fn]
    rows += [[fn]] + [
        [f"Synthetic calibration, {p}"] + [f1(100 * v["synthetic"][k][p]) for k in levels]
        for p in ("all", "dev", "test")
    ]
    for key, label in (
        ("dev", "Calibrated on development, evaluated on test"),
        ("test", "Calibrated on test, evaluated on development"),
        ("other sources", "Calibrated on the other sources"),
    ):
        rows.append([label] + [f1(100 * v[key][k]["coverage"]) for k in levels])
    rows += [
        ["Median width, " + label] + [f3(v[key][k]["width"]) for k in levels]
        for key, label in (
            ("other sources", "other sources"),
            ("synthetic", "synthetic calibration"),
            ("dev", "calibrated on development"),
        )
    ]
    rows.append(
        [
            f"90% intervals on the synthetic test examples: {100 * syn[fn]['coverage']:.1f}%; largest source quantile: at least {min(CM[f'conservative|{fn}']['sources'].values()):.1f}%, median width {CM[f'conservative|{fn}']['width']:.3f}"
        ]
    )
table(
    "Supplementary Table 14. Coverage of conformal intervals (%)",
    ["Calibration"] + [f"{100 * float(k):.0f}%" for k in levels],
    rows,
)
G = {fn: CM[f"sources|{fn}"] for fn in S.FUN}
rows = [
    [s, v["pops"], v["samples"]]
    + [
        c
        for fn in S.FUN
        for c in (f1(G[fn][s]["coverage"]), f3(G[fn][s]["rmse"][SP]), f3(G[fn][s]["rmse"][real[fn]["strongest"]]))
    ]
    for s, v in G[ER].items()
]
rows.append(
    ["95% CI of the average", "", ""] + [c for fn in S.FUN for c in (interval(CM[f"coverage_ci|{fn}"]), "", "")]
)
table(
    "Supplementary Table 14, continued. Source groups",
    ["Source group", "Number", "Samples"]
    + [f"{fn}, {c}" for fn in S.FUN for c in ("coverage", "Spec-PFN", "strongest")],
    rows,
)

# ---------------------------------------- prior and components
M = list(FD["generator_share"]["models"].values())
rows = [
    [round(100 * s), next(r["examples"] for r in M if r["share"] == s)]
    + [f3(np.mean([r[f"{fn}|{p}"] for r in M if r["share"] == s])) for fn in S.FUN for p in ("dev", "test")]
    for s in sorted({r["share"] for r in M})
]
table(
    "Supplementary Table 15. Share of generator-based training examples (%)",
    ["Share", "Examples"] + [f"{fn}, {p}" for fn in S.FUN for p in ("dev", "test")],
    rows,
)
table(
    "Supplementary Table 15, continued. Two correction models and their average",
    ["Model"] + [f"{fn}, {p}" for fn in S.FUN for p in ("dev", "test")],
    [
        [m] + [f3(FD["models"][fn][m][p]) for fn in S.FUN for p in ("dev", "test")]
        for m in ("Spec-PFN (mixed-prior model)", "Spec-PFN (closed-form model)", SP)
    ],
)
K, parts = FD["components"], ("all", "dev", "test", "synthetic")
names = [k for k in K[ER] if not k.startswith(("without ", "subset ")) and "training examples" not in k]
rows = [
    [k] + [f3(K[fn][k][p]) if k in K[fn] else "" for fn in S.FUN for p in parts]
    for k in sorted(names, key=lambda k: (k != "reference model", K[ER][k]["all"]))
]
spread = lambda fn, p: (
    interval([f(K[fn][f"subset {s}"][p] for s in range(5)) for f in (min, max)], f3)
    if p in ("all", "synthetic")
    else ""
)
table(
    "Supplementary Table 16. Models with one component removed or changed",
    ["Model"] + [f"{fn}, {p}" for fn in S.FUN for p in parts],
    rows + [["five random 80% subsets"] + [spread(fn, p) for fn in S.FUN for p in parts]],
)
rows = []
for fn in S.FUN:
    rows += [[fn]] + [
        [
            g,
            v["examples"],
            f3(v["in_prior"]),
            f3(v["held_out"]),
            f"{v['best_classical']:.3f} ({v['best_name']})",
            f3(v["real"]),
        ]
        for g, v in FD["held_out"][fn].items()
    ]
table(
    "Supplementary Table 17. Family groups held out of the prior",
    ["Family group", "Examples", "In prior", "Held out", "Best classical", "Real, held out"],
    rows,
)
Z = FD["training_size"]
table(
    "Supplementary Table 17, continued. Number of training examples",
    ["Examples", "Synthetic", "Standard deviation", "Real", "Standard deviation"],
    [
        [m] + [f3(Z[k][i]) for k in ("synthetic", "synthetic_sd", "real", "real_sd")]
        for i, m in enumerate(Z["examples"])
    ],
)
table(
    "Supplementary Table 18. Training on real samples",
    ["Training", *S.FUN],
    [[m] + [f3(FD["real_training"][fn][m]) for fn in S.FUN] for m in FD["real_training"][ER]]
    + [["Spec-PFN, simulated examples"] + [f3(real[fn]["rmse"][SP]["all"]) for fn in S.FUN]],
)

# ---------------------------------------- wide representations, neural recordings, classes, applications
rows = []
for fn in S.FUN:
    W, N = FD["wide"][fn], FD["neural"][fn]
    rows += [[fn], ["Population value", ""] + [f1(v) for v in W["truth"]] + [""] + [f1(v) for v in N["truth"]]]
    rows += [
        [m] + [f3(v) for d in (W, N) for v in d["rmse"][m]]
        for m in [SP, "original models"] + by_error({m: W["rmse"][m][0] for m in CLASSICAL})[1:]
    ]
    rows += [
        ["Coverage, 32 populations (%)", f1(W["coverage_real"]), "", "", "", f1(N["coverage_real"])],
        ["Coverage, same type (%)", f1(W["coverage_same"]), "", "", "", f1(N["coverage_same"])],
    ]
table(
    "Supplementary Table 19. Wide representations and neural recordings",
    ["Method", "Wide, all"] + [f"wide {k}" for k in (1, 2, 3)] + ["Neural, all"] + [f"neural {k}" for k in (1, 2, 3)],
    rows,
)
LINES[-1:] = ["Wide representations 1 to 3: " + "; ".join(FD["wide"][ER]["populations"]), ""]
rows = []
for fn in S.FUN:
    o = FD["classes"][fn]
    rows += [[f"{fn} ({o['ordering']['equal|close|pairs']} closely matched pairs, coverage {o['coverage']:.1f}%)"]]
    rows += [
        [m]
        + [f3(o["by_n"][n][m]) for n in NUMBERS]
        + [f3(o["rmse"][m])]
        + [f1(o["ordering"][f"{mode}|close|{m}"]) for mode in ("equal", "different")]
        for m in by_error(o["rmse"])
    ]
table(
    "Supplementary Table 20. Single image classes: RMSE and closely matched pairs ordered correctly (%)",
    ["Method", *NUMBERS, "All", "Equal n", "Different n"],
    rows,
)
A, Y, sizes = FD["depth"], FD["dynamics"], ("50", "100", "200")
table(
    "Supplementary Table 21. Depth profile (mean absolute error of the averages) and training dynamics",
    ["Method"] + [f"{c}, {n}" for c in ("depth", "dynamics", "rank agreement") for n in sizes],
    [
        [m]
        + [f3(A[m][n]) for n in sizes]
        + [f3(Y["rmse"][m][n]) for n in sizes]
        + [f"{Y['tau'][m][n]:.2f}" for n in sizes]
        for m in METHODS
    ],
)
for key, title in (
    ("vendi", "Supplementary Table 21, continued. Vendi score of CIFAR-10 image sets"),
    ("generated", "Supplementary Table 22. Vendi score of generated images"),
):
    V = FD[key]
    table(
        f"{title}, {V['pairs']['equal']} and {V['pairs']['different']} pairs",
        ["Method", "25", *NUMBERS, "All", "Equal n (%)", "Different n (%)"],
        [
            [m]
            + [f3(V["rmse"][m][n]) for n in ("25", *NUMBERS, "all")]
            + [f1(100 * V["ordered"][k][m]) for k in ("equal", "different")]
            for m in by_error({m: V["rmse"][m]["all"] for m in CLASSICAL})
        ],
    )
open(S.RESULTS + "/tables.txt", "w").write("\n".join(LINES))
print("\n".join(LINES))

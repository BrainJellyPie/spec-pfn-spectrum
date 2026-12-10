"""Stage 8: transfer populations and larger samples, evaluated with the trained Spec-PFN models.
  part dino   : DINOv2 ViT-S/14 (self-supervised vision transformer, timm weights vit_small_patch14_dinov2.lvd142m) applied
                in numpy to the 10,000 CIFAR-10 test images at 112 x 112 pixels; class-token outputs of blocks 4, 8 and the
                final normalised embedding become three new populations (p = 384), saved to pops_dinov2.
  part feat   : core (n = 50..400 x 20) and edge (n = 25, 800 x 10) samples of the new populations, with the same features,
                bank and evaluation-only baselines as stage 4, plus the closed-form model's own features (cf_tasks).
  part large  : n = 1,600 (x 10 samples) for every original population, beyond the prior's sample-size range, with the
                full features of both models.
usage: python s8_transfer_populations.py dino|feat|large [worker k of K]"""
import os, sys, json, struct, time, zlib, io, glob
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import specpfn_lib as S

W = os.environ.get("SPEC_WORKDIR", "work")
PD = W + "/pubdata"
POPR = W + "/pops_dinov2"
part = sys.argv[1]
wk, K = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
t0 = time.time()


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data = f.read()
    dts = {"F32": np.float32, "F16": np.float16, "BF16": None}
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        raw = data[v["data_offsets"][0]:v["data_offsets"][1]]
        if v["dtype"] == "BF16":
            a = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            out[k] = a.view(np.float32).reshape(v["shape"])
        else:
            out[k] = np.frombuffer(raw, dtype=dts[v["dtype"]]).astype(np.float32).reshape(v["shape"])
    return out


def layernorm(x, w, b, eps=1e-6):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def gelu(x):
    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def dino_forward(Wt, X, grid, take=(3, 7, 11)):
    """X: (B, H, W, 3) normalised images; returns class tokens after the blocks in `take` (last one after final norm)."""
    B = X.shape[0]
    P = 14
    w = Wt["patch_embed.proj.weight"]                         # (384, 3, 14, 14)
    x = X.reshape(B, grid, P, grid, P, 3).transpose(0, 1, 3, 5, 2, 4).reshape(B, grid * grid, 3 * P * P)
    x = x @ w.reshape(w.shape[0], -1).T + Wt["patch_embed.proj.bias"]
    pe = Wt["pos_embed"][0]
    cls_pe, grid_pe = pe[:1], pe[1:]
    g0 = int(round(np.sqrt(len(grid_pe))))
    from scipy.ndimage import zoom
    gp = zoom(grid_pe.reshape(g0, g0, -1), (grid / g0, grid / g0, 1), order=3).reshape(grid * grid, -1)
    x = np.concatenate([np.repeat(Wt["cls_token"].reshape(1, 1, -1) + cls_pe[None], B, 0), x + gp[None]], 1)
    D = x.shape[-1]
    H = 6
    outs = []
    for i in range(12):
        pre = f"blocks.{i}."
        h = layernorm(x, Wt[pre + "norm1.weight"], Wt[pre + "norm1.bias"])
        qkv = h @ Wt[pre + "attn.qkv.weight"].T + Wt[pre + "attn.qkv.bias"]
        q, k, v = np.split(qkv.reshape(B, -1, 3, H, D // H).transpose(2, 0, 3, 1, 4), 3)
        q, k, v = q[0], k[0], v[0]
        a = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D // H)
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        o = (a @ v).transpose(0, 2, 1, 3).reshape(B, -1, D)
        o = o @ Wt[pre + "attn.proj.weight"].T + Wt[pre + "attn.proj.bias"]
        x = x + Wt[pre + "ls1.gamma"] * o
        h = layernorm(x, Wt[pre + "norm2.weight"], Wt[pre + "norm2.bias"])
        h = gelu(h @ Wt[pre + "mlp.fc1.weight"].T + Wt[pre + "mlp.fc1.bias"]) @ Wt[pre + "mlp.fc2.weight"].T + Wt[pre + "mlp.fc2.bias"]
        x = x + Wt[pre + "ls2.gamma"] * h
        if i in take:
            outs.append(layernorm(x, Wt["norm.weight"], Wt["norm.bias"])[:, 0] if i == 11 else x[:, 0].copy())
    return outs


if part == "dino":
    import pyarrow.parquet as pq
    from PIL import Image
    import urllib.request
    pth = PD + "/dinov2_vits14.safetensors"
    if not os.path.exists(pth):
        urllib.request.urlretrieve("https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/main/model.safetensors", pth)
    Wt = load_safetensors(pth)
    T = pq.read_table(PD + "/cifar10_test.parquet").to_pandas()
    col = [c for c in T.columns if "im" in c][0]
    lab = T[[c for c in T.columns if "label" in c][0]].to_numpy().astype(int)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    res, feats = 112, [[], [], []]
    for s in range(0, len(T), 250):
        X = np.stack([np.asarray(Image.open(io.BytesIO(d["bytes"])).convert("RGB").resize((res, res), Image.BICUBIC), np.float32) for d in T[col][s:s + 250]])
        X = ((X / 255.0 - mean) / std).astype(np.float32)
        for k, o in enumerate(dino_forward(Wt, X, res // 14)):
            feats[k].append(o.astype(np.float32))
        print(s, "%.0fs" % (time.time() - t0), flush=True)
    os.makedirs(POPR, exist_ok=True)
    man = {}
    for k, tag in enumerate(["block 4 class token", "block 8 class token", "final embedding"]):
        F = np.concatenate(feats[k]).astype(np.float64)
        F = F[:, F.std(0) > 0]
        name = f"DINOv2 ViT-S/14 CIFAR-10 {tag}"
        fn = "dinov2_" + tag.replace(" ", "_") + ".npy"
        np.save(POPR + "/" + fn, F.astype(np.float32))
        man[name] = dict(file=fn, set="new", modality="pretrained self-supervised vision transformer", p=int(F.shape[1]), N=int(F.shape[0]))
        lam = np.linalg.eigvalsh(np.cov(F, rowvar=False))[::-1]
        print(name, F.shape, "erank %.1f" % np.exp(S.funcs(np.clip(lam, 0, None))[0]), flush=True)
    json.dump(man, open(POPR + "/manifest_dinov2.json", "w"), indent=1)
    # check that the final embedding carries class information: linear classifier trained on 5,000 and tested on 5,000 images
    from sklearn.linear_model import LogisticRegression
    Fz = np.concatenate(feats[2])
    mu, sd = Fz[:5000].mean(0), Fz[:5000].std(0) + 1e-6
    clf = LogisticRegression(max_iter=2000, C=1.0).fit((Fz[:5000] - mu) / sd, lab[:5000])
    acc = float(clf.score((Fz[5000:] - mu) / sd, lab[5000:]))
    json.dump({"dinov2_linear_acc_5k_5k": acc}, open(POPR + "/dinov2_check.json", "w"))
    print("linear classifier accuracy", acc, "%.0fs" % (time.time() - t0))

else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cf_tasks as CF
    if part == "feat":
        MAN = json.load(open(POPR + "/manifest_dinov2.json"))
        POPDIR, OUT = POPR, W + "/realfeat_dinov2"
        GRID = [(n, 20, "core") for n in (50, 100, 200, 400)] + [(25, 10, "edge"), (800, 10, "edge")]
    else:
        MAN = {}
        for f in sorted(glob.glob(W + "/pops/manifest_*.json")):
            MAN.update(json.load(open(f)))
        POPDIR, OUT = W + "/pops", W + "/realfeat_n1600"
        GRID = [(1600, 10, "xl")]
    os.makedirs(OUT, exist_ok=True)
    names = sorted(MAN)
    for pi, name in enumerate(names):
        if pi % K != wk:
            continue
        fn = OUT + "/" + MAN[name]["file"].replace(".npy", ".npz")
        if os.path.exists(fn):
            continue
        X = np.load(POPDIR + "/" + MAN[name]["file"]).astype(np.float64)
        N, p = X.shape
        truth = S.funcs(S.pop_truth(X))
        R = dict(n=[], rep=[], grid=[], F=[], E=[], onls=[], boot=[], siminv=[], F4=[], E4=[])
        for n, reps, g in GRID:
            if n > N // 4:
                continue
            for rep in range(reps):
                rng = np.random.default_rng([zlib.crc32(name.encode()), n, rep, 7])
                Xs = X[rng.choice(N, n, replace=False)]
                F, E = S.estimators_features(Xs, rng)
                R["n"].append(n); R["rep"].append(rep); R["grid"].append(g); R["F"].append(F); R["E"].append(E)
                try:
                    R["onls"].append(S.official_nls(Xs))
                except Exception:
                    R["onls"].append(np.full(2, np.nan))
                if g == "core":
                    R["boot"].append(S.bootstrap_bc(Xs, rng, B=20)); R["siminv"].append(S.sim_inversion(Xs, rng))
                else:
                    R["boot"].append(np.full(2, np.nan)); R["siminv"].append(np.full(2, np.nan))
                F4, E4 = CF.estimators_features(Xs, np.random.default_rng([zlib.crc32(name.encode()), n, rep, 11]))
                R["F4"].append(F4); R["E4"].append(E4)
        if not R["n"]:
            continue
        np.savez(fn, name=name, truth=truth, N=N, p=p, **{k: np.array(v) for k, v in R.items()})
        print("%-55s p=%4d %.0fs" % (name, p, time.time() - t0), flush=True)
    print("done %.0fs" % (time.time() - t0))

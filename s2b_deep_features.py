"""Stage 2b: representations of pretrained and trained networks (new populations and application data).
  * ResNet-18 (ImageNet-1k, timm resnet18.a1_in1k weights), numpy forward pass, CIFAR-10 test (10k) and train (50k)
    images resized to 64x64; global-average-pooled output of the stem and of all 8 residual blocks.
  * all-MiniLM-L6-v2 sentence embeddings (ONNX, mean pooling + L2 normalisation) of Gutenberg sentences,
    Shakespeare lines and AG News texts.
  * training dynamics: a 784-512-256-10 ReLU MLP trained on Fashion-MNIST with Adam; hidden-layer
    representations of 10k held-out images at log-spaced checkpoints.
Run with BLAS threads pinned to 1."""
import os, sys, json, struct, time, io, re, zipfile, gzip, urllib.request
import numpy as np

W = os.environ.get("SPEC_WORKDIR", "work")
PD = W + "/pubdata"
OUT = W + "/pops"
APP = W + "/apps"
os.makedirs(OUT, exist_ok=True)
os.makedirs(APP, exist_ok=True)
t0 = time.time()
MAN = {}
part = sys.argv[1] if len(sys.argv) > 1 else "all"


def save(name, X, group, modality, note=""):
    X = np.asarray(X, np.float32)
    X = X[:, X.std(0) > 0]
    fn = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") + ".npy"
    np.save(OUT + "/" + fn, X)
    MAN[name] = dict(file=fn, N=int(X.shape[0]), p=int(X.shape[1]), set=group, modality=modality, note=note)
    print("  %-52s N=%7d p=%4d  %s  %.0fs" % (name, X.shape[0], X.shape[1], group, time.time() - t0), flush=True)


# ------------------------------------------------------------------ ResNet-18 in numpy
def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data = f.read()
    dts = {"F32": np.float32, "F16": np.float16, "I64": np.int64}
    return {k: np.frombuffer(data[v["data_offsets"][0]:v["data_offsets"][1]], dtype=dts[v["dtype"]]).reshape(v["shape"])
            for k, v in hdr.items() if k != "__metadata__"}


SW = np.lib.stride_tricks.sliding_window_view


def conv(x, w, b, stride, pad):
    O, C, kh, kw = w.shape
    if pad:
        x = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    N, H, Wd, _ = x.shape
    Ho, Wo = (H - kh) // stride + 1, (Wd - kw) // stride + 1
    if kh == 1:
        y = x[:, :Ho * stride:stride, :Wo * stride:stride, :].reshape(-1, C) @ w.reshape(O, C).T
    else:
        P = SW(x, (kh, kw), axis=(1, 2))[:, ::stride, ::stride][:, :Ho, :Wo]
        y = P.reshape(N * Ho * Wo, C * kh * kw) @ w.reshape(O, C * kh * kw).T
    return (y + b).reshape(N, Ho, Wo, O)


def maxpool(x):
    x = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), constant_values=-np.inf)
    Ho = (x.shape[1] - 3) // 2 + 1
    return SW(x, (3, 3), axis=(1, 2))[:, ::2, ::2][:, :Ho, :Ho].max(axis=(4, 5))


class ResNet18:
    def __init__(self, path):
        Wt = load_safetensors(path)
        self.Wt = Wt

        def fold(wk, bk):
            g, b, m, v = (Wt[bk + s].astype(np.float64) for s in (".weight", ".bias", ".running_mean", ".running_var"))
            s = g / np.sqrt(v + 1e-5)
            return (Wt[wk] * s[:, None, None, None]).astype(np.float32), (b - m * s).astype(np.float32)
        self.stem = fold("conv1.weight", "bn1")
        self.blocks = []
        for L in range(1, 5):
            for i in range(2):
                pre = f"layer{L}.{i}"
                st = 2 if (L > 1 and i == 0) else 1
                ds = fold(pre + ".downsample.0.weight", pre + ".downsample.1") if pre + ".downsample.0.weight" in Wt else None
                self.blocks.append((pre, st, fold(pre + ".conv1.weight", pre + ".bn1"), fold(pre + ".conv2.weight", pre + ".bn2"), ds))
        self.fc = (Wt["fc.weight"].astype(np.float32), Wt["fc.bias"].astype(np.float32))

    def forward(self, x):
        feats = []
        x = np.maximum(conv(x, *self.stem, 2, 3), 0)
        x = maxpool(x)
        feats.append(x.mean((1, 2)))
        for pre, st, c1, c2, ds in self.blocks:
            o = np.maximum(conv(x, *c1, st, 1), 0)
            o = conv(o, *c2, 1, 1)
            x = np.maximum(o + (conv(x, *ds, st, 0) if ds is not None else x), 0)
            feats.append(x.mean((1, 2)))
        logits = feats[-1] @ self.fc[0].T + self.fc[1]
        return feats, logits


LAYERS = ["stem"] + [f"layer{L}.{i}" for L in range(1, 5) for i in range(2)]


def cifar_images(path):
    import pyarrow.parquet as pq
    from PIL import Image
    T = pq.read_table(path).to_pandas()
    col = [c for c in T.columns if "im" in c][0]
    lab = [c for c in T.columns if "label" in c][0]
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    X = np.stack([np.asarray(Image.open(io.BytesIO(d["bytes"])).convert("RGB").resize((64, 64), Image.BILINEAR), np.float32) for d in T[col]])
    return ((X / 255.0 - mean) / std).astype(np.float32), T[lab].to_numpy().astype(int)


def cifar_chunks(path, size=5000):
    """decode and normalise CIFAR images in chunks (the 50k training split does not fit in memory at once)."""
    import pyarrow.parquet as pq
    from PIL import Image
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    pf = pq.ParquetFile(path)
    for rb in pf.iter_batches(batch_size=size):
        T = rb.to_pandas()
        col = [c for c in T.columns if "im" in c][0]
        lab = [c for c in T.columns if "label" in c][0]
        X = np.stack([np.asarray(Image.open(io.BytesIO(d["bytes"])).convert("RGB").resize((64, 64), Image.BILINEAR), np.float32) for d in T[col]])
        yield ((X / 255.0 - mean) / std).astype(np.float32), T[lab].to_numpy().astype(int)


if part == "resnet_train":
    net = ResNet18(PD + "/resnet18_a1_in1k.safetensors")
    pth = PD + "/cifar10_train.parquet"
    if not os.path.exists(pth):
        urllib.request.urlretrieve("https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/train-00000-of-00001.parquet", pth)
    F = [[] for _ in LAYERS]
    ys, top = [], []
    for X, y in cifar_chunks(pth):
        for a in range(0, len(X), 200):
            fe, lo = net.forward(X[a:a + 200])
            for j, f in enumerate(fe):
                F[j].append(f.astype(np.float32))
            top.append(lo.argmax(1))
        ys.append(y)
        print("   train chunk done, %d images  %.0fs" % (sum(len(v) for v in ys), time.time() - t0), flush=True)
    np.savez(APP + "/resnet18_cifar10_train.npz", y=np.concatenate(ys), top1=np.concatenate(top), **{L: np.vstack(f) for L, f in zip(LAYERS, F)})
    from sklearn.linear_model import LogisticRegression
    tr = np.load(APP + "/resnet18_cifar10_train.npz")
    te = np.load(APP + "/resnet18_cifar10_test.npz")
    mu, sd = tr["layer4.1"].mean(0), tr["layer4.1"].std(0) + 1e-6
    clf = LogisticRegression(max_iter=300, C=0.5).fit((tr["layer4.1"][:20000] - mu) / sd, tr["y"][:20000])
    acc = clf.score((te["layer4.1"] - mu) / sd, te["y"])
    print("ResNet-18 linear-probe accuracy on CIFAR-10 test: %.3f" % acc, flush=True)
    json.dump({"resnet18_linear_probe_acc": float(acc)}, open(APP + "/resnet_linear_probe.json", "w"))
    for L in ("layer1.1", "layer2.1", "layer3.1", "layer4.1"):   # manifest entries for the test-split populations
        save(f"ResNet-18 (ImageNet) CIFAR-10 {L} output", te[L], "new", "pretrained vision network")

if part in ("all", "resnet"):
    net = ResNet18(PD + "/resnet18_a1_in1k.safetensors")
    for split in ("test",):
        pth = PD + f"/cifar10_{split}.parquet"
        if not os.path.exists(pth):
            urllib.request.urlretrieve(f"https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/{split}-00000-of-00001.parquet", pth)
        X, y = cifar_images(pth)
        print(split, X.shape, "%.0fs" % (time.time() - t0), flush=True)
        F = [[] for _ in LAYERS]
        top = []
        for a in range(0, len(X), 200):
            fe, lo = net.forward(X[a:a + 200])
            for j, f in enumerate(fe):
                F[j].append(f)
            top.append(lo.argmax(1))
            if a % 5000 == 0:
                print("   batch", a, "%.0fs" % (time.time() - t0), flush=True)
        F = [np.vstack(f).astype(np.float32) for f in F]
        np.savez(APP + f"/resnet18_cifar10_{split}.npz", y=y, top1=np.concatenate(top), **{L: f for L, f in zip(LAYERS, F)})
        if split == "test":
            for L, f in zip(LAYERS, F):
                if L in ("layer1.1", "layer2.1", "layer3.1", "layer4.1"):
                    save(f"ResNet-18 (ImageNet) CIFAR-10 {L} output", f, "new", "pretrained vision network")
        del X
    # linear probe on penultimate features (train -> test)
    from sklearn.linear_model import LogisticRegression
    tr = np.load(APP + "/resnet18_cifar10_train.npz")
    te = np.load(APP + "/resnet18_cifar10_test.npz")
    mu, sd = tr["layer4.1"].mean(0), tr["layer4.1"].std(0) + 1e-6
    clf = LogisticRegression(max_iter=300, C=0.5).fit((tr["layer4.1"][:20000] - mu) / sd, tr["y"][:20000])
    acc = clf.score((te["layer4.1"] - mu) / sd, te["y"])
    print("ResNet-18 linear-probe accuracy on CIFAR-10 test: %.3f" % acc, flush=True)
    json.dump({"resnet18_linear_probe_acc": float(acc)}, open(APP + "/resnet_linear_probe.json", "w"))

if part in ("all", "minilm"):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(PD + "/minilm.onnx", so, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(PD + "/minilm_tokenizer.json")
    tok.enable_truncation(max_length=64)
    names = [i.name for i in sess.get_inputs()]

    def embed(texts):
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), 384), np.float32)
        for a in range(0, len(texts), 64):
            idx = order[a:a + 64]
            enc = tok.encode_batch([texts[i] for i in idx])
            L = max(len(e.ids) for e in enc)
            ids = np.array([e.ids + [0] * (L - len(e.ids)) for e in enc], np.int64)
            am = np.array([[1] * len(e.ids) + [0] * (L - len(e.ids)) for e in enc], np.int64)
            feed = {"input_ids": ids, "attention_mask": am}
            if "token_type_ids" in names:
                feed["token_type_ids"] = np.zeros_like(ids)
            h = sess.run(None, feed)[0]
            e = (h * am[..., None]).sum(1) / am.sum(1, keepdims=True)
            out[idx] = e / np.linalg.norm(e, axis=1, keepdims=True)
        return out

    rng = np.random.default_rng(3)
    z = zipfile.ZipFile(PD + "/gutenberg.zip")
    sents = []
    for f in z.namelist():
        if f.endswith(".txt"):
            txt = re.sub(r"\s+", " ", z.read(f).decode("latin-1"))
            sents += [s for s in re.split(r"(?<=[.!?])\s+", txt) if 6 <= len(s.split()) <= 50]
    sents = list(dict.fromkeys(sents))
    texts = {"Gutenberg sentences": [sents[i] for i in rng.choice(len(sents), 10000, replace=False)]}
    lines = [l.strip() for l in open(PD + "/tinyshakespeare.txt").read().split("\n") if len(l.split()) >= 5 and not l.strip().endswith(":")]
    lines = list(dict.fromkeys(lines))
    texts["Shakespeare lines"] = [lines[i] for i in rng.choice(len(lines), min(10000, len(lines)), replace=False)]
    try:
        pth = PD + "/agnews_train.parquet"
        if not os.path.exists(pth):
            urllib.request.urlretrieve("https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/train-00000-of-00001.parquet", pth)
        import pyarrow.parquet as pq
        T = pq.read_table(pth).to_pandas()
        texts["AG News articles"] = [T["text"].iloc[i] for i in rng.choice(len(T), 10000, replace=False)]
    except Exception as ex:
        print("AG News unavailable:", repr(ex)[:150], flush=True)
    for nm, tx in texts.items():
        E = embed(tx)
        save(f"MiniLM-L6 sentence embeddings, {nm}", E, "new", "pretrained language model")
        print("MiniLM done %.0fs" % (time.time() - t0), flush=True)

if part in ("all", "dynamics"):
    from sklearn.neural_network import MLPClassifier

    def idx_images(path):
        with gzip.open(path) as f:
            b = f.read()
        return np.frombuffer(b, np.uint8, offset=16).reshape(-1, 784).astype(np.float64) / 255.0
    X = idx_images(PD + "/fashion_train-images-idx3-ubyte.gz")
    with gzip.open(PD + "/fashion_train-labels-idx1-ubyte.gz") as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8).astype(int)
    Xtr, ytr, Xho, yho = X[:50000], y[:50000], X[50000:], y[50000:]
    mlp = MLPClassifier(hidden_layer_sizes=(512, 256), learning_rate_init=1e-3, batch_size=128, random_state=0, max_iter=1)
    rng = np.random.default_rng(0)
    CK = [1, 3, 10, 30, 100, 300, 1000, 2000, 4000, 8000]
    H1, H2, ACC = [], [], []
    step = 0
    perm = rng.permutation(50000)
    pos = 0
    for ck in CK:
        while step < ck:
            if pos + 128 > 50000:
                perm = rng.permutation(50000)
                pos = 0
            b = perm[pos:pos + 128]
            pos += 128
            mlp.partial_fit(Xtr[b], ytr[b], classes=np.arange(10))
            step += 1
        h1 = np.maximum(Xho @ mlp.coefs_[0] + mlp.intercepts_[0], 0)
        h2 = np.maximum(h1 @ mlp.coefs_[1] + mlp.intercepts_[1], 0)
        H1.append(h1.astype(np.float32))
        H2.append(h2.astype(np.float32))
        ACC.append(mlp.score(Xho, yho))
        print("  step %5d  held-out accuracy %.3f  %.0fs" % (ck, ACC[-1], time.time() - t0), flush=True)
    np.savez(APP + "/fashion_mlp_dynamics.npz", steps=np.array(CK), acc=np.array(ACC), H1=np.stack(H1), H2=np.stack(H2))

json.dump(MAN, open(OUT + f"/manifest_part2_{part}.json", "w"), indent=1)
print("done %.0fs" % (time.time() - t0))

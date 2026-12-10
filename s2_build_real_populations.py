"""Stage 2: build the real representation populations (rows = items, columns = units) and save them as float32 .npy.
dev set: development populations used for model selection (21); new set: test populations (11).
Also saves ResNet-18 block outputs for CIFAR-10 train+test (depth-profile and Vendi applications).
Run with BLAS threads pinned to 1."""
import os, sys, gzip, json, re, struct, time, zipfile, io
import numpy as np

W = os.environ.get("SPEC_WORKDIR", "work")
PD = W + "/pubdata"
OUT = W + "/pops"
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
MAN = {}


def save(name, X, group, modality, note=""):
    X = np.asarray(X, np.float32)
    X = X[:, X.std(0) > 0]
    fn = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") + ".npy"
    np.save(OUT + "/" + fn, X)
    MAN[name] = dict(file=fn, N=int(X.shape[0]), p=int(X.shape[1]), set=group, modality=modality, note=note)
    print("  %-52s N=%7d p=%4d  %s  %.0fs" % (name, X.shape[0], X.shape[1], group, time.time() - t0), flush=True)


def idx_images(path):
    with gzip.open(path) as f:
        b = f.read()
    n, r, c = struct.unpack(">III", b[4:16])
    return np.frombuffer(b, np.uint8, offset=16).reshape(n, r * c).astype(np.float64)


def idx_labels(path):
    with gzip.open(path) as f:
        b = f.read()
    return np.frombuffer(b, np.uint8, offset=8).astype(int)


from sklearn.neural_network import MLPClassifier

rng = np.random.default_rng(77)
# ---------------------------------------------------------------- dev set
for ds in ("mnist", "fashion"):
    X = idx_images(f"{PD}/{ds}_train-images-idx3-ubyte.gz") / 255.0
    y = idx_labels(f"{PD}/{ds}_train-labels-idx1-ubyte.gz")
    v = X.var(0)
    cc = rng.choice(np.where(v > 1e-4)[0], 300, replace=False)
    save(f"{ds} pixels (300 random pixels)", X[:, cc], "dev", "images: pixels")
    Wr = rng.standard_normal((784, 300)) / np.sqrt(784)
    save(f"{ds} random-ReLU features", np.maximum((X - X.mean(0)) @ Wr, 0), "dev", "random features")
    idx = rng.choice(len(X), 15000, replace=False)
    mlp = MLPClassifier(hidden_layer_sizes=(256,), max_iter=10, random_state=0).fit(X[idx], y[idx])
    save(f"{ds} trained MLP hidden layer", np.maximum(X @ mlp.coefs_[0] + mlp.intercepts_[0], 0), "dev", "trained network layers")
    mlp2 = MLPClassifier(hidden_layer_sizes=(200, 120), max_iter=10, random_state=1).fit(X[idx], y[idx])
    h1 = np.maximum(X @ mlp2.coefs_[0] + mlp2.intercepts_[0], 0)
    save(f"{ds} 2-layer MLP, 2nd hidden layer", np.maximum(h1 @ mlp2.coefs_[1] + mlp2.intercepts_[1], 0), "dev", "trained network layers")
    Xi = (X[:30000]).reshape(-1, 28, 28)
    Wc = rng.standard_normal((8, 5, 5)) / 5.0
    out = []
    for a in range(0, len(Xi), 3000):
        P = np.lib.stride_tricks.sliding_window_view(Xi[a:a + 3000], (5, 5), axis=(1, 2))
        Z = np.maximum(np.einsum("nijkl,fkl->nfij", P, Wc), 0)
        out.append(Z.reshape(len(Z), 8, 6, 4, 6, 4).mean((3, 5)).reshape(len(Z), -1))
    save(f"{ds} random-CNN features", np.vstack(out), "dev", "random features")
raw = np.loadtxt(gzip.open(PD + "/covtype.data.gz"), delimiter=",")
Xc, yc = raw[:, :-1], raw[:, -1].astype(int)
Xc = (Xc - Xc.mean(0)) / (Xc.std(0) + 1e-9)
Xc = Xc[:, Xc.std(0) > 0]
save("covtype standardised features", Xc, "dev", "tabular")
idx = rng.choice(len(Xc), 15000, replace=False)
mlpc = MLPClassifier(hidden_layer_sizes=(128,), max_iter=15, random_state=0).fit(Xc[idx], yc[idx])
save("covtype trained MLP hidden layer", np.maximum(Xc @ mlpc.coefs_[0] + mlpc.intercepts_[0], 0), "dev", "trained network layers")
save("covtype random-ReLU features", np.maximum(Xc @ (rng.standard_normal((Xc.shape[1], 200)) / np.sqrt(Xc.shape[1])), 0), "dev", "random features")
del raw
L = [l.split(",") for l in open(PD + "/letter.data").read().strip().split("\n")]
yl = np.array([l[0] for l in L])
Xl = np.array([[float(v) for v in l[1:]] for l in L])
Xl = (Xl - Xl.mean(0)) / (Xl.std(0) + 1e-9)
mlpl = MLPClassifier(hidden_layer_sizes=(128,), max_iter=30, random_state=0).fit(Xl[:12000], yl[:12000])
save("letter trained MLP hidden layer", np.maximum(Xl @ mlpl.coefs_[0] + mlpl.intercepts_[0], 0), "dev", "trained network layers")
save("letter random-ReLU features", np.maximum(Xl @ (rng.standard_normal((16, 200)) / 4.0), 0), "dev", "random features")
for k, nm in [("glove50", "GloVe-50"), ("glove100", "GloVe-100"), ("glove200", "GloVe-200"), ("glove_tw50", "GloVe-Twitter-50"), ("glove_tw100", "GloVe-Twitter-100")]:
    save(nm + " word vectors", np.load(f"{PD}/{k}_top100k.npy"), "dev", "word embeddings", "100k most frequent words")
from sklearn.utils.extmath import randomized_svd
z = zipfile.ZipFile(PD + "/gutenberg.zip")
words = []
for f in z.namelist():
    if f.endswith(".txt"):
        words += re.findall(r"[a-z']+", z.read(f).decode("latin-1").lower())
voc, inv = np.unique(np.array(words), return_inverse=True)
top = np.argsort(-np.bincount(inv))[:5000]
mp = np.full(len(voc), -1)
mp[top] = np.arange(5000)
w = mp[inv]
C = np.zeros((5000, 5000))
for off in (1, 2):
    a, b = w[:-off], w[off:]
    ok = (a >= 0) & (b >= 0)
    np.add.at(C, (a[ok], b[ok]), 1.0)
    np.add.at(C, (b[ok], a[ok]), 1.0)
tot = C.sum()
pr = C.sum(1) / tot
with np.errstate(divide="ignore"):
    PMI = np.log(np.maximum(C / tot, 1e-300) / np.outer(pr, pr))
PPMI = np.where(C > 0, np.maximum(PMI, 0), 0)
U, s, _ = randomized_svd(PPMI, 100, random_state=0)
save("Gutenberg PPMI-SVD word vectors", U * np.sqrt(s), "dev", "word embeddings")
del C, PMI, PPMI
# ---------------------------------------------------------------- new set: word vectors
for k, nm in [("glove300", "GloVe-300 word vectors"), ("glove_tw200", "GloVe-Twitter-200 word vectors"),
              ("w2v_gnews300", "word2vec GoogleNews-300 vectors"), ("fasttext_wiki300", "fastText wiki-news-300 vectors")]:
    save(nm, np.load(f"{PD}/{k}_top100k.npy"), "new", "word embeddings", "100k most frequent words")
json.dump(MAN, open(OUT + "/manifest_part1.json", "w"), indent=1)
print("part 1 done %.0fs" % (time.time() - t0))

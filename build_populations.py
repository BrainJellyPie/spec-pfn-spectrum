"""Populations from pixels, random features, trained perceptrons, tables and word vectors: the 21 development populations
and the four test populations of word vectors. Output: <work>/pops
"""

import gzip
import re
import zipfile

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.utils.extmath import randomized_svd

from source_data import DATA, PopulationFolder, idx_images, idx_labels

POPS, rng = PopulationFolder("pops", "vectors"), np.random.default_rng(77)
relu = lambda x: np.maximum(x, 0)


def add(name, X, modality, part="dev"):
    POPS.add(name, X, set=part, modality=modality)


# ---------------------------------------- MNIST and Fashion-MNIST
for name in ("mnist", "fashion"):
    X, y = idx_images(name), idx_labels(name)
    add(
        f"{name} pixels (300 random pixels)",
        X[:, rng.choice(np.where(X.var(0) > 1e-4)[0], 300, replace=False)],
        "images: pixels",
    )
    W = rng.standard_normal((784, 300)) / np.sqrt(784)
    add(f"{name} random-ReLU features", relu((X - X.mean(0)) @ W), "random features")
    rows = rng.choice(len(X), 15000, replace=False)
    net = MLPClassifier(hidden_layer_sizes=(256,), max_iter=10, random_state=0).fit(X[rows], y[rows])
    add(f"{name} trained MLP hidden layer", relu(X @ net.coefs_[0] + net.intercepts_[0]), "trained network layers")
    net = MLPClassifier(hidden_layer_sizes=(200, 120), max_iter=10, random_state=1).fit(X[rows], y[rows])
    h = relu(X @ net.coefs_[0] + net.intercepts_[0])
    add(f"{name} 2-layer MLP, 2nd hidden layer", relu(h @ net.coefs_[1] + net.intercepts_[1]), "trained network layers")
    images, filters, out = X[:30000].reshape(-1, 28, 28), rng.standard_normal((8, 5, 5)) / 5.0, []
    for a in range(0, len(images), 3000):
        patches = np.lib.stride_tricks.sliding_window_view(images[a : a + 3000], (5, 5), axis=(1, 2))
        Z = relu(np.einsum("nijkl,fkl->nfij", patches, filters))
        out.append(Z.reshape(len(Z), 8, 6, 4, 6, 4).mean((3, 5)).reshape(len(Z), -1))  # average pooling on a 6 x 6 grid
    add(f"{name} random-CNN features", np.vstack(out), "random features")

# ---------------------------------------- covertype and letter
D = np.loadtxt(gzip.open(DATA + "/covtype.data.gz"), delimiter=",")
X, y = D[:, :-1], D[:, -1].astype(int)
X = (X - X.mean(0)) / (X.std(0) + 1e-9)
X = X[:, X.std(0) > 0]
add("covtype standardised features", X, "tabular")
rows = rng.choice(len(X), 15000, replace=False)
net = MLPClassifier(hidden_layer_sizes=(128,), max_iter=15, random_state=0).fit(X[rows], y[rows])
add("covtype trained MLP hidden layer", relu(X @ net.coefs_[0] + net.intercepts_[0]), "trained network layers")
add(
    "covtype random-ReLU features",
    relu(X @ (rng.standard_normal((X.shape[1], 200)) / np.sqrt(X.shape[1]))),
    "random features",
)
lines = [line.split(",") for line in open(DATA + "/letter.data").read().split()]
X, y = np.array([[float(v) for v in line[1:]] for line in lines]), np.array([line[0] for line in lines])
X = (X - X.mean(0)) / (X.std(0) + 1e-9)
net = MLPClassifier(hidden_layer_sizes=(128,), max_iter=30, random_state=0).fit(X[:12000], y[:12000])
add("letter trained MLP hidden layer", relu(X @ net.coefs_[0] + net.intercepts_[0]), "trained network layers")
add("letter random-ReLU features", relu(X @ (rng.standard_normal((16, 200)) / 4.0)), "random features")

# ---------------------------------------- word vectors, 100,000 most frequent words
for file, name, part in (
    ("glove50", "GloVe-50 word vectors", "dev"),
    ("glove100", "GloVe-100 word vectors", "dev"),
    ("glove200", "GloVe-200 word vectors", "dev"),
    ("glove_tw50", "GloVe-Twitter-50 word vectors", "dev"),
    ("glove_tw100", "GloVe-Twitter-100 word vectors", "dev"),
    ("glove300", "GloVe-300 word vectors", "test"),
    ("glove_tw200", "GloVe-Twitter-200 word vectors", "test"),
    ("w2v_gnews300", "word2vec GoogleNews-300 vectors", "test"),
    ("fasttext_wiki300", "fastText wiki-news-300 vectors", "test"),
):
    add(name, np.load(f"{DATA}/{file}_top100k.npy"), "word embeddings", part)

# ---------------------------------------- co-occurrence vectors of the Gutenberg books
words, vocabulary = [], 5000
with zipfile.ZipFile(DATA + "/gutenberg.zip") as z:
    for f in z.namelist():
        if f.endswith(".txt"):
            words += re.findall(r"[a-z']+", z.read(f).decode("latin-1").lower())
_, index = np.unique(np.array(words), return_inverse=True)
position = np.full(index.max() + 1, -1)
position[np.argsort(-np.bincount(index))[:vocabulary]] = np.arange(vocabulary)
w, counts = position[index], np.zeros((vocabulary, vocabulary))
for distance in (1, 2):
    a, b = w[:-distance], w[distance:]
    k = (a >= 0) & (b >= 0)
    np.add.at(counts, (a[k], b[k]), 1.0)
    np.add.at(counts, (b[k], a[k]), 1.0)
total, share = counts.sum(), counts.sum(1) / counts.sum()
pmi = np.log(np.maximum(counts / total, 1e-300) / np.outer(share, share))  # pointwise mutual information
U, s, _ = randomized_svd(np.where(counts > 0, relu(pmi), 0), 100, random_state=0)
add("Gutenberg PPMI-SVD word vectors", U * np.sqrt(s), "word embeddings")

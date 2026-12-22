"""Representations of networks for the test populations and the applications.
usage: python network_representations.py resnet18    stem and residual blocks of ResNet-18 (timm weights resnet18.a1_in1k), averaged over
                                                      positions, for the CIFAR-10 images at 64 x 64 -> <work>/apps/resnet18_cifar10_*.npz;
                                                      the last block of each stage gives four test populations
       python network_representations.py minilm      sentence embeddings of all-MiniLM-L6-v2, three test populations
       python network_representations.py dynamics    hidden layers of a 784-512-256-10 perceptron at ten training steps on
                                                      Fashion-MNIST, for 10,000 held-out images -> <work>/apps/fashion_mlp_dynamics.npz
"""

import os
import re
import sys
import zipfile

import numpy as np

from source_data import APPS, DATA, RESNET18_BLOCKS, PopulationFolder, cifar_batches, download, idx_images, idx_labels

windows, task = np.lib.stride_tricks.sliding_window_view, sys.argv[1]
os.makedirs(APPS, exist_ok=True)
relu = lambda x: np.maximum(x, 0)


# ---------------------------------------- ResNet-18
def convolution(x, w, b, stride, pad):
    """x: items x height x width x channels."""
    O, C, kh, kw = w.shape
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    P = windows(x, (kh, kw), axis=(1, 2))[:, ::stride, ::stride]
    return (P.reshape(-1, C * kh * kw) @ w.reshape(O, -1).T + b).reshape(*P.shape[:3], O)


def max_pooling(x):
    x = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), constant_values=-np.inf)
    return windows(x, (3, 3), axis=(1, 2))[:, ::2, ::2].max(axis=(4, 5))


class ResNet18:
    def __init__(self, path):
        from safetensors.numpy import load_file

        self.w = load_file(path)
        self.stem, self.blocks = self.layer("conv1", "bn1"), []
        for name in RESNET18_BLOCKS[1:]:
            short = (
                self.layer(name + ".downsample.0", name + ".downsample.1")
                if name + ".downsample.0.weight" in self.w
                else None
            )
            self.blocks.append(
                (
                    2 if name in ("layer2.0", "layer3.0", "layer4.0") else 1,
                    self.layer(name + ".conv1", name + ".bn1"),
                    self.layer(name + ".conv2", name + ".bn2"),
                    short,
                )
            )

    def layer(self, conv, norm):
        """weights and bias of a convolution combined with its batch normalization."""
        gain, bias, mean, var = (
            self.w[f"{norm}.{k}"].astype(np.float64) for k in ("weight", "bias", "running_mean", "running_var")
        )
        s = gain / np.sqrt(var + 1e-5)
        return (self.w[conv + ".weight"] * s[:, None, None, None]).astype(np.float32), (bias - mean * s).astype(
            np.float32
        )

    def __call__(self, x):
        """outputs of the stem and of the eight residual blocks, averaged over positions."""
        x = max_pooling(relu(convolution(x, *self.stem, 2, 3)))
        out = [x.mean((1, 2))]
        for stride, first, second, short in self.blocks:
            h = convolution(relu(convolution(x, *first, stride, 1)), *second, 1, 1)
            x = relu(h + (x if short is None else convolution(x, *short, stride, 0)))
            out.append(x.mean((1, 2)))
        return out


def resnet18():
    net, pops = ResNet18(DATA + "/resnet18_a1_in1k.safetensors"), PopulationFolder("pops", "resnet18")
    for split in ("train", "test"):
        F, y = [[] for _ in RESNET18_BLOCKS], []
        for X, labels in cifar_batches(split, 200, 64):
            for out, f in zip(F, net(X)):
                out.append(f.astype(np.float32))
            y.append(labels)
        F = {name: np.vstack(f) for name, f in zip(RESNET18_BLOCKS, F)}
        np.savez(f"{APPS}/resnet18_cifar10_{split}.npz", y=np.concatenate(y), **F)
    for name in ("layer1.1", "layer2.1", "layer3.1", "layer4.1"):
        pops.add(
            f"ResNet-18 (ImageNet) CIFAR-10 {name} output", F[name], set="test", modality="pretrained vision network"
        )


# ---------------------------------------- MiniLM
def minilm():
    import onnxruntime as ort
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    session, tokenizer = ort.InferenceSession(
        DATA + "/minilm.onnx", providers=["CPUExecutionProvider"]
    ), Tokenizer.from_file(DATA + "/minilm_tokenizer.json")
    tokenizer.enable_truncation(max_length=64)
    inputs = [i.name for i in session.get_inputs()]

    def embed(texts):
        """mean over the tokens of every text, scaled to unit length."""
        order, out = np.argsort([len(t) for t in texts]), np.zeros((len(texts), 384), np.float32)
        for a in range(0, len(texts), 64):
            rows = order[a : a + 64]
            codes = [c.ids for c in tokenizer.encode_batch([texts[i] for i in rows])]
            length = max(map(len, codes))
            ids, mask = (
                np.array([f(c) + [0] * (length - len(c)) for c in codes], np.int64)
                for f in (list, lambda c: [1] * len(c))
            )
            values = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            h = session.run(None, {k: values[k] for k in inputs})[0]
            e = (h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            out[rows] = e / np.linalg.norm(e, axis=1, keepdims=True)
        return out

    rng, sentences = np.random.default_rng(3), []
    with zipfile.ZipFile(DATA + "/gutenberg.zip") as z:
        for f in z.namelist():
            if f.endswith(".txt"):
                text = re.sub(r"\s+", " ", z.read(f).decode("latin-1"))
                sentences += [s for s in re.split(r"(?<=[.!?])\s+", text) if 6 <= len(s.split()) <= 50]
    lines = [
        line.strip()
        for line in open(DATA + "/tinyshakespeare.txt").read().split("\n")
        if len(line.split()) >= 5 and not line.strip().endswith(":")
    ]
    news = pq.read_table(
        download("agnews_train.parquet", "datasets/fancyzhx/ag_news/resolve/main/data/train-00000-of-00001.parquet")
    )["text"].to_pylist()
    pops = PopulationFolder("pops", "minilm")
    for name, texts in (
        ("Gutenberg sentences", list(dict.fromkeys(sentences))),
        ("Shakespeare lines", list(dict.fromkeys(lines))),
        ("AG News articles", news),
    ):
        chosen = [texts[i] for i in rng.choice(len(texts), min(10000, len(texts)), replace=False)]
        pops.add(
            f"MiniLM-L6 sentence embeddings, {name}", embed(chosen), set="test", modality="pretrained language model"
        )


# ---------------------------------------- training dynamics
def dynamics():
    from sklearn.neural_network import MLPClassifier

    X, y = idx_images("fashion"), idx_labels("fashion")
    held_out, steps, H1, H2 = X[50000:], [1, 3, 10, 30, 100, 300, 1000, 2000, 4000, 8000], [], []
    net = MLPClassifier(
        hidden_layer_sizes=(512, 256), learning_rate_init=1e-3, batch_size=128, random_state=0, max_iter=1
    )
    rng = np.random.default_rng(0)
    order, first = rng.permutation(50000), 0
    for step in range(1, steps[-1] + 1):
        if first + 128 > 50000:
            order, first = rng.permutation(50000), 0
        rows, first = order[first : first + 128], first + 128
        net.partial_fit(X[rows], y[rows], classes=np.arange(10))
        if step in steps:
            h = relu(held_out @ net.coefs_[0] + net.intercepts_[0])
            H1.append(h.astype(np.float32))
            H2.append(relu(h @ net.coefs_[1] + net.intercepts_[1]).astype(np.float32))
    np.savez(APPS + "/fashion_mlp_dynamics.npz", steps=np.array(steps), H1=np.stack(H1), H2=np.stack(H2))


{"resnet18": resnet18, "minilm": minilm, "dynamics": dynamics}[task]()

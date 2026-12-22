"""Reading the source data and writing populations (rows = items, columns = units)."""

import gzip
import io
import json
import os
import re

import numpy as np

import specpfn_lib as S

DATA, APPS = S.WORK + "/data", S.WORK + "/apps"
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array(
    [0.229, 0.224, 0.225], np.float32
)  # ImageNet statistics
RESNET18_BLOCKS = ["stem"] + [f"layer{l}.{i}" for l in range(1, 5) for i in range(2)]
CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


class PopulationFolder:
    """populations of one folder with a manifest that describes them; units with zero variance are removed."""

    def __init__(self, folder, part=""):
        self.path, self.man = f"{S.WORK}/{folder}", {}
        self.file = f"{self.path}/manifest{'_' + part if part else ''}.json"
        os.makedirs(self.path, exist_ok=True)

    def add(self, name, X, **info):
        X = np.asarray(X, np.float32)
        X = X[:, X.std(0) > 0]
        file = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") + ".npy"
        np.save(f"{self.path}/{file}", X)
        self.man[name] = dict(info, file=file, N=int(X.shape[0]), p=int(X.shape[1]))
        json.dump(self.man, open(self.file, "w"), indent=1)
        print(f"{name}: {X.shape[0]} items, {X.shape[1]} units")


def idx_images(name):
    """images of an IDX file with values between 0 and 1."""
    with gzip.open(f"{DATA}/{name}_train-images-idx3-ubyte.gz") as f:
        return np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784).astype(np.float64) / 255.0


def idx_labels(name):
    with gzip.open(f"{DATA}/{name}_train-labels-idx1-ubyte.gz") as f:
        return np.frombuffer(f.read(), np.uint8, offset=8).astype(int)


def download(file, url):
    """path of a source file, which is downloaded if it does not exist."""
    import urllib.request

    path = f"{DATA}/{file}"
    if not os.path.exists(path):
        urllib.request.urlretrieve("https://huggingface.co/" + url, path)
    return path


def cifar_batches(split, size, resolution, mode="BILINEAR", items=None):
    """normalized CIFAR-10 images (items x height x width x channels) and their labels, in batches of the given size."""
    import pyarrow.parquet as pq
    from PIL import Image

    path = download(
        f"cifar10_{split}.parquet", f"datasets/uoft-cs/cifar10/resolve/main/plain_text/{split}-00000-of-00001.parquet"
    )
    first = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=size):
        T = batch.to_pandas()
        if items is not None and first >= items:
            return
        first += len(T)
        images, labels = (next(T[c] for c in T.columns if key in c) for key in ("im", "label"))
        X = np.stack(
            [
                np.asarray(
                    Image.open(io.BytesIO(d["bytes"]))
                    .convert("RGB")
                    .resize((resolution, resolution), getattr(Image, mode)),
                    np.float32,
                )
                for d in images
            ]
        )
        yield ((X / 255.0 - MEAN) / STD).astype(np.float32), labels.to_numpy().astype(int)

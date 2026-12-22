"""Forward passes of pretrained networks in PyTorch; every function returns the outputs of the layers averaged over
positions.
"""

import numpy as np
import torch
import torch.nn.functional as TF
from scipy.ndimage import zoom

torch.set_grad_enabled(False)


def batch_norm(x, w, name):
    return TF.batch_norm(x, *(w[f"{name}.{k}"] for k in ("running_mean", "running_var", "weight", "bias")), False)


def resnet(w, x, depth):
    """ResNet-18 or ResNet-50 with the parameter names of timm: outputs of the stem and of all residual blocks."""
    x = TF.max_pool2d(TF.relu(batch_norm(TF.conv2d(x, w["conv1.weight"], stride=2, padding=3), w, "bn1")), 3, 2, 1)
    out = [x.mean((2, 3)).numpy()]
    for stage, blocks in enumerate({18: (2, 2, 2, 2), 50: (3, 4, 6, 3)}[depth], 1):
        for i in range(blocks):
            k, stride = f"layer{stage}.{i}", 2 if (stage > 1 and i == 0) else 1
            if depth == 18:
                h = TF.relu(batch_norm(TF.conv2d(x, w[k + ".conv1.weight"], stride=stride, padding=1), w, k + ".bn1"))
                h = batch_norm(TF.conv2d(h, w[k + ".conv2.weight"], padding=1), w, k + ".bn2")
            else:
                h = TF.relu(batch_norm(TF.conv2d(x, w[k + ".conv1.weight"]), w, k + ".bn1"))
                h = TF.relu(batch_norm(TF.conv2d(h, w[k + ".conv2.weight"], stride=stride, padding=1), w, k + ".bn2"))
                h = batch_norm(TF.conv2d(h, w[k + ".conv3.weight"]), w, k + ".bn3")
            if k + ".downsample.0.weight" in w:
                x = batch_norm(TF.conv2d(x, w[k + ".downsample.0.weight"], stride=stride), w, k + ".downsample.1")
            x = TF.relu(h + x)
            out.append(x.mean((2, 3)).numpy())
    return out


def dinov2(w, x, heads=6):
    """DINOv2 ViT-S/14 for square images: class token after each of the 12 blocks, and the same tokens after the final
    normalization.
    """
    side, position, width = x.shape[-1] // 14, w["pos_embed"][0], w["pos_embed"].shape[-1]
    old = int(round((len(position) - 1) ** 0.5))
    grid = (
        zoom(position[1:].reshape(old, old, width).numpy(), (side / old, side / old, 1), order=3)
        .reshape(side * side, width)
        .astype(np.float32)
    )
    x = TF.conv2d(x, w["patch_embed.proj.weight"], w["patch_embed.proj.bias"], stride=14).flatten(2).transpose(
        1, 2
    ) + torch.from_numpy(grid)
    x = torch.cat([(w["cls_token"] + position[:1]).expand(len(x), -1, -1), x], 1)
    layer_norm = lambda x, k: TF.layer_norm(x, (width,), w[k + ".weight"], w[k + ".bias"], 1e-6)
    linear = lambda x, k: TF.linear(x, w[k + ".weight"], w[k + ".bias"])
    out, normalized = [], []
    for i in range(12):
        k = f"blocks.{i}."
        q, key, value = (
            linear(layer_norm(x, k + "norm1"), k + "attn.qkv")
            .reshape(len(x), -1, 3, heads, width // heads)
            .permute(2, 0, 3, 1, 4)
        )
        h = TF.scaled_dot_product_attention(q, key, value).transpose(1, 2).reshape(x.shape)
        x = x + w[k + "ls1.gamma"] * linear(h, k + "attn.proj")
        x = x + w[k + "ls2.gamma"] * linear(TF.gelu(linear(layer_norm(x, k + "norm2"), k + "mlp.fc1")), k + "mlp.fc2")
        out.append(x[:, 0].numpy().copy())
        normalized.append(layer_norm(x[:, 0], "norm").numpy())
    return out, normalized


def dcgan(w, z):
    """images of a DCGAN generator for latent vectors z."""
    layers = sorted({int(k.split(".")[1]) for k in w})
    convolutions, x = [k for k in layers if f"main.{k}.running_mean" not in w], z[:, :, None, None]
    for c, k in enumerate(convolutions):
        first = c == 0 or w[f"main.{k}.weight"].shape[-1] == 1
        x = TF.conv_transpose2d(
            x, w[f"main.{k}.weight"], w.get(f"main.{k}.bias"), stride=1 if first else 2, padding=0 if first else 1
        )
        x = torch.tanh(x) if k == convolutions[-1] else TF.relu(batch_norm(x, w, f"main.{k + 1}"))
    return x

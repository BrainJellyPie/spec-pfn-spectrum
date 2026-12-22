"""Layers of seven pretrained networks for the CIFAR-10 test images, each layer as one population.
usage: python layer_populations.py NETWORK
  resnet18       stem and 8 residual blocks, from network_representations.py
  resnet50       stem and 16 residual blocks (timm weights resnet50.a1_in1k), images at 64 x 64; the outputs of stages 3 and 4 also form
                 two of the wide representations
  dinov2         class token after each of the 12 blocks of DINOv2 ViT-S/14, images at 112 x 112; the
                 concatenated tokens of the last four blocks after the final normalization form a wide representation
  convnext, efficientnet, mobilenet      stem and all blocks of ConvNeXt-Nano, EfficientNet-B0 and MobileNetV3-Large, images at 64 x 64
  mixer          the 12 blocks of MLP-Mixer-B/16, first 5,000 images at 224 x 224
Outputs of convolutional blocks are averaged over positions and those of the Mixer over tokens. Output:
<work>/pops_layers and <work>/pops_wide
"""

import sys

import numpy as np
import torch
from safetensors.torch import load_file

from networks import dinov2, resnet
from source_data import APPS, DATA, MEAN, RESNET18_BLOCKS, STD, PopulationFolder, cifar_batches, download

TIMM = {
    "convnext": ("ConvNeXt-Nano", "convnext_nano", "convnext_nano_d1h-7eb4bdea.pth"),
    "efficientnet": ("EfficientNet-B0", "efficientnet_b0", "efficientnet_b0_ra-3dd342df.pth"),
    "mobilenet": ("MobileNetV3-Large", "mobilenetv3_large_100", "mobilenetv3_large_100_ra-f55367f5.pth"),
    "mixer": ("MLP-Mixer-B/16", "mixer_b16_224", "jx_mixer_b16_224-76587d61.pth"),
}


def collect(forward, *args, **kw):
    """outputs of every layer for all images."""
    F = [forward(torch.from_numpy(X).permute(0, 3, 1, 2)) for X, _ in cifar_batches("test", *args, **kw)]
    return [np.concatenate(f) for f in zip(*F)]


def add_layers(net, layers, first=0):
    for depth, X in enumerate(layers, first):
        pops.add(f"{net} layer {depth:02d}", X, net=net, depth=depth)


def timm_layers(name):
    """outputs of all blocks of a timm model."""
    import timm

    _, architecture, file = TIMM[name]
    model, weights = timm.create_model(architecture, pretrained=False).eval(), torch.load(
        f"{DATA}/{file}", map_location="cpu", weights_only=True
    )
    weights = weights.get("model", weights)
    if name == "convnext":
        from timm.models.convnext import checkpoint_filter_fn

        weights = checkpoint_filter_fn(weights, model)
    model.load_state_dict(weights)
    if name == "convnext":
        modules = [model.stem] + [block for stage in model.stages for block in stage.blocks]
    elif name == "mixer":
        modules = list(model.blocks)
    else:
        modules = [model.bn1] + [block for stage in model.blocks for block in stage]
    out = []
    for m in modules:
        m.register_forward_hook(
            lambda _, __, h: out.append((h.mean((2, 3)) if h.ndim == 4 else h.mean(1)).numpy().copy())
        )

    def forward(x):
        out.clear()
        if name == "mixer":  # this model expects values between -1 and 1
            x = (x * torch.tensor(STD)[None, :, None, None] + torch.tensor(MEAN)[None, :, None, None] - 0.5) / 0.5
        model(x)
        return list(out)

    return collect(forward, 25, 224, "BICUBIC", items=5000) if name == "mixer" else collect(forward, 100, 64, "BICUBIC")


if __name__ == "__main__":
    name = sys.argv[1]
    pops = PopulationFolder("pops_layers", name)
    if name == "resnet18":
        Z = np.load(APPS + "/resnet18_cifar10_test.npz")
        add_layers("ResNet-18", [Z[block] for block in RESNET18_BLOCKS])
    elif name == "resnet50":
        w = load_file(DATA + "/resnet50.safetensors")
        layers, wide = collect(lambda x: resnet(w, x, 50), 100, 64), PopulationFolder("pops_wide", name)
        add_layers("ResNet-50", layers)
        for stage, depth in ((3, 13), (4, 16)):
            wide.add(
                f"ResNet-50 (ImageNet) CIFAR-10 stage {stage} output",
                layers[depth],
                set="test",
                modality="wide representation",
            )
    elif name == "dinov2":
        w = load_file(
            download(
                "dinov2_vits14.safetensors", "timm/vit_small_patch14_dinov2.lvd142m/resolve/main/model.safetensors"
            )
        )
        F = collect(lambda x: sum(dinov2(w, x), []), 100, 112, "BICUBIC")
        tokens, normalized = F[:12], F[12:]
        add_layers("DINOv2 ViT-S/14", tokens, first=1)
        PopulationFolder("pops_wide", name).add(
            "DINOv2 ViT-S/14 CIFAR-10 class tokens of the last four blocks",
            np.concatenate(normalized[8:], 1),
            set="test",
            modality="wide representation",
        )
    else:
        add_layers(TIMM[name][0], timm_layers(name), first=int(name == "mixer"))

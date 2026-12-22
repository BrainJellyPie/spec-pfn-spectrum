"""Images drawn from a DCGAN trained on CIFAR-10 with the latent vector scaled by s = 0.1 to 1.0, 10,000 images for each
s, and their representations in the final block of ResNet-18 (images at 64 x 64). Output:
<work>/apps/dcgan_features.npz
"""

import numpy as np
import torch
from safetensors.torch import load_file

from networks import dcgan, resnet
from source_data import APPS, DATA, MEAN, STD

generator = {
    k.replace("module.", ""): v
    for k, v in torch.load(DATA + "/netG_epoch_199.pth", map_location="cpu", weights_only=True).items()
}
network, F = load_file(DATA + "/resnet18_a1_in1k.safetensors"), {}
mean, std = (torch.tensor(v)[None, :, None, None] for v in (MEAN, STD))
for k in range(1, 11):
    torch.manual_seed(k)
    out = []
    for _ in range(50):
        images = dcgan(generator, torch.randn(200, 100) * (k / 10)) * 0.5 + 0.5
        images = torch.nn.functional.interpolate(images, size=64, mode="bilinear", align_corners=False)
        out.append(resnet(network, (images - mean) / std, 18)[-1])
    F[f"s{k / 10}"] = np.concatenate(out)
np.savez(APPS + "/dcgan_features.npz", **F)

"""Representations of single classes: the outputs of the stem and of the eight residual blocks of ResNet-18 for the 5,000
CIFAR-10 training images of each class form 90 populations. Output: <work>/pops_classes
"""

import numpy as np

from source_data import APPS, CIFAR_CLASSES, RESNET18_BLOCKS, PopulationFolder

pops, Z = PopulationFolder("pops_classes"), np.load(APPS + "/resnet18_cifar10_train.npz")
y = Z["y"]
for depth, block in enumerate(RESNET18_BLOCKS):
    F = Z[block]
    for k, name in enumerate(CIFAR_CLASSES):
        pops.add(f"class {name}, layer {depth}", F[y == k], net=name, depth=depth)

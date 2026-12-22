# Spec-PFN

Code for "Training on simulated spectra recovers the dimensionality of learned representations from few samples".

Spec-PFN estimates the effective rank and $d_{90}$ of the covariance of a representation from a small sample and gives a
conformal interval for each estimate. Gradient-boosted trees trained on simulated populations correct the median of three
classical estimates.

## Requirements

Python 3.13 with the packages in `requirements.txt`. PyTorch, timm, safetensors and h5py are only needed to compute the
representations of pretrained networks and to read the neural recordings. The comparison with the QuEST function needs R and the source
files of the package nlshrink.

## Data

The source files are read from `work/data/`. The environment variable `SPEC_WORKDIR` changes the working directory `work/`.

| Files | Source |
|---|---|
| `mnist_train-*.gz`, `fashion_train-*.gz` | training images and labels of MNIST and Fashion-MNIST |
| `covtype.data.gz`, `letter.data` | covertype and letter recognition, UCI Machine Learning Repository |
| `glove50`, `glove100`, `glove200`, `glove300`, `glove_tw50`, `glove_tw100`, `glove_tw200`, `w2v_gnews300`, `fasttext_wiki300`, each with the ending `_top100k.npy` | vectors of the 100,000 most frequent words of GloVe, GloVe Twitter, word2vec (Google News) and fastText (Wikipedia and news) |
| `gutenberg.zip`, `tinyshakespeare.txt` | books of Project Gutenberg, works of Shakespeare |
| `minilm.onnx`, `minilm_tokenizer.json` | sentence encoder all-MiniLM-L6-v2 |
| `resnet18_a1_in1k.safetensors`, `resnet50.safetensors` | timm weights resnet18.a1_in1k and resnet50.a1_in1k |
| `convnext_nano_d1h-7eb4bdea.pth`, `efficientnet_b0_ra-3dd342df.pth`, `mobilenetv3_large_100_ra-f55367f5.pth`, `jx_mixer_b16_224-76587d61.pth` | timm weights of ConvNeXt-Nano, EfficientNet-B0, MobileNetV3-Large and MLP-Mixer-B/16 |
| `netG_epoch_199.pth` | generator of a DCGAN trained on CIFAR-10, https://github.com/csinva/gan-vae-pretrained-pytorch |
| `neural/*.h5` | recordings of mouse visual cortex, https://doi.org/10.5281/zenodo.18156776 |

CIFAR-10, AG News and the weights of DINOv2 ViT-S/14 are downloaded when they are first used.

## Running the experiments

`python run_all_specpfn_experiments.py` runs all scripts in order. The comparison with the QuEST function is a separate command,
`Rscript quest_inversion.R work/quest NLSHRINK_R`, which reads the samples written by `write_quest_samples.py`. Results are written to
`results/` and figures to `figures/`. Rounding in the linear algebra libraries can change single estimates slightly between machines, and
RMSEs by about 0.001.

| Step | Scripts |
|---|---|
| Methods | `specpfn_lib.py` (mixed prior, spectral features, classical estimators), `closedform_prior.py` (closed-form prior and its features), `specpfn_model.py` (correction and scale models), `networks.py` (forward passes of pretrained networks) |
| Populations | `build_populations.py`, `network_representations.py`, `layer_populations.py`, `class_populations.py`, `neural_populations.py`, `generated_images.py` |
| Simulated examples | `generate_prior.py`, `train_closed_form.py examples`, `extended_prior.py` |
| Samples and classical estimates | `sample_features.py` |
| Training | `select_generator_share.py`, `train_models.py`, `training_size.py`, `train_closed_form.py train`, `extended_models.py train` |
| Estimates | `estimates.py`, `extended_models.py evaluate`, `bias_maps.py`, `applications.py`, `write_quest_samples.py`, `quest_inversion.R` |
| Analyses | `comparisons.py`, `layer_metrics.py`, `class_metrics.py`, `combinations.py`, `real_training.py`, `population_values.py`, `ideal_shrinkage.py`, `moment_contrasts.py`, `model_variants.py`, `run_time.py` |
| Figures and tables | `figure_data.py`, `supplementary_tables.py`, `plot_method_figure.py`, `plot_from_json.py` |

The first lines of each script describe its arguments and its output.

## Figures and tables

| Result | Script | Source |
|---|---|---|
| Fig. 1 | `plot_method_figure.py` | |
| Figs. 2 to 6 | `plot_from_json.py` | `results/figure_data.json` |
| Table 1, Supplementary Tables 1 to 22 | `supplementary_tables.py` | `results/figure_data.json` |

Supplementary Tables 23 to 25 list the settings of the populations, the prior and the training.

## Estimates for other representations

After training, `python estimate.py SAMPLE.npy` prints the effective rank and $d_{90}$ of a sample (items x units) with 90% intervals, and
`python estimate.py FIRST.npy SECOND.npy` adds the interval for the ratio of the two representations. The functions can also be imported:

```python
import numpy as np
from estimate import estimate, ratio

first, second = estimate(np.load("first.npy")), estimate(np.load("second.npy"))
print(first["effective rank"]["estimate"], first["effective rank"]["interval"])
print(ratio(first, second)["effective rank"])
```

# Spec-PFN

Code for "Training on simulated spectra recovers the dimensionality of learned representations from few samples".
Spec-PFN estimates the effective rank and $d_{90}$ of a representation's covariance from a small sample, with a
conformal interval, by correcting classical estimates with gradient-boosted trees trained on simulated populations.

## Requirements
Python 3 with numpy, scipy, pandas, scikit-learn, lightgbm, pyarrow, onnxruntime, tokenizers and matplotlib.
All stages run on CPU.

## Data
Public data sets and model weights are read from `work/pubdata/`:
MNIST and Fashion-MNIST (IDX files), the covertype and letter data sets, GloVe, GloVe Twitter, word2vec GoogleNews and
fastText wiki-news vectors (100,000 most frequent words, saved as `*_top100k.npy`), a collection of Project Gutenberg
books (`gutenberg.zip`), the works of Shakespeare (`tinyshakespeare.txt`), the ResNet-18 (`resnet18_a1_in1k.safetensors`)
and all-MiniLM-L6-v2 (`minilm.onnx`, `minilm_tokenizer.json`) weights. CIFAR-10, AG News and the DINOv2 ViT-S/14 weights
are downloaded on first use. The working directory can be changed with the environment variable `SPEC_WORKDIR`.

## Running
`python run_all_specpfn_experiments.py` runs all stages in order. Its docstring lists each stage with its arguments:

| Stage | Script | Content |
|---|---|---|
| s1 | `s1_generate_prior.py` | synthetic prior (mixed and Vendi versions) |
| s2 | `s2_build_real_populations.py`, `s2b_deep_features.py` | 32 real populations and application populations |
| s4 | `s4_real_features.py` | features and classical estimates on the real samples |
| s3c | `s3c_prior_mixture.py` | share of generator-based examples, selected on the development populations |
| s3 | `s3_train.py`, `s3b_scaling.py` | mixed-prior model, ablations, training-size curves, Vendi model |
| s3f | `s3f_train_closedform.py` | closed-form correction model |
| s5 | `s5b_closedform_real.py`, `s5_evaluate_real.py` | evaluation on the real populations |
| s3d, s3e | `s3d_variants.py`, `s3e_prior_ensemble.py` | model comparisons on the development populations |
| s6 | `s6_synthetic_and_apps.py` | bias maps, depth profile, training dynamics, Vendi score |
| s8 | `s8_transfer_populations.py`, `s8b_transfer_eval.py` | DINOv2 populations and samples of 1,600 items |
| s10 | `s10_nonlinear_shrinkage.py` | nonlinear shrinkage as a comparison method |
| s7, s8c, s9 | `s7_metrics.py`, `s8c_timing.py`, `s9_analyses.py` | tables, figure data, run time and further analyses |
| figures | `plot_from_json.py`, `plot_method_figure.py` | Figs. 1 to 5 |

`specpfn_lib.py` contains the mixed prior, the spectral features and the classical estimators, `specpfn_model.py` the
correction and scale models, and `cf_spectra.py`, `cf_features.py`, `cf_prior.py` and `cf_tasks.py` the closed-form prior
and features of the closed-form correction model. Results are written to `results/`, and `plot_from_json.py` draws
Figs. 2 to 5 from `results/figure_data.json`.

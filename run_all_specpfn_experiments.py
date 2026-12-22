"""All experiments of the paper in their order; each entry of STEPS is one command. Intermediate files are written to the
working directory (environment variable SPEC_WORKDIR, default work/) and results to results/ (SPEC_OUT). The
comparison with the QuEST function also needs Rscript quest_inversion.R work/quest NLSHRINK_R between
write_quest_samples.py and figure_data.py.
"""

import os
import subprocess
import sys

NETWORKS = ("resnet18", "resnet50", "dinov2", "convnext", "efficientnet", "mobilenet", "mixer")
GROUPS = ("real", "large", "wide", "neural", "layers", "classes")
STEPS = [
    # populations
    "build_populations.py",
    "network_representations.py resnet18",
    "network_representations.py minilm",
    "network_representations.py dynamics",
    "class_populations.py",
    *(f"layer_populations.py {n}" for n in NETWORKS),
    "neural_populations.py",
    "generated_images.py",
    # simulated examples
    "generate_prior.py mixed 0 30",
    "generate_prior.py vendi 0 20",
    "train_closed_form.py examples",
    "extended_prior.py mixed 0 10 240",
    "extended_prior.py closed_form 0 19 200",
    # samples of the populations and their classical estimates
    *(f"sample_features.py {g}" for g in GROUPS),
    # models
    "select_generator_share.py",
    "train_models.py mixed",
    "train_models.py vendi",
    "train_models.py components 0",
    "train_models.py components 1",
    "training_size.py",
    "train_closed_form.py train",
    "extended_models.py train",
    "extended_models.py train eight",
    # estimates
    *(f"estimates.py {g}" for g in GROUPS),
    "extended_models.py evaluate",
    "extended_models.py evaluate eight",
    "bias_maps.py",
    "applications.py features",
    "applications.py estimates",
    "write_quest_samples.py",
    # analyses
    "comparisons.py",
    "layer_metrics.py",
    "class_metrics.py",
    "combinations.py",
    "real_training.py",
    "population_values.py",
    "ideal_shrinkage.py",
    "moment_contrasts.py",
    "model_variants.py",
    "run_time.py",
    # figures and tables
    "figure_data.py",
    "supplementary_tables.py",
    "plot_method_figure.py",
    "plot_from_json.py",
]

if __name__ == "__main__":
    folder = os.path.dirname(os.path.abspath(__file__))
    for step in STEPS:
        script, *arguments = step.split()
        subprocess.run([sys.executable, os.path.join(folder, script), *arguments], check=True)

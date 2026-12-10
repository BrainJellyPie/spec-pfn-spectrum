"""Spec-PFN: all experiments, in order. CPU only; BLAS threads pinned to 1 per process.
Stages write to $SPEC_WORKDIR (intermediate) and results/ (results the figures are drawn from).
  s1  synthetic prior tasks              python s1_generate_prior.py main 0 30 ; python s1_generate_prior.py vendi 0 8
  s2  real populations (dev + new)       python s2_build_real_populations.py ; python s2b_deep_features.py resnet ;
                                         python s2b_deep_features.py resnet_train ; python s2b_deep_features.py minilm ;
                                         python s2b_deep_features.py dynamics
  s4  real-sample features + baselines   python s4_real_features.py
  s3c prior mixture, chosen on DEV       python s3c_prior_mixture.py   -> per-functional share of finite-population tasks
                                         (chosen: 0.2 for log effective rank, 0.46 for log d90; passed as SPEC_FP_SHARE)
  s3  training                           SPEC_FP_SHARE=0.2,0.46 python s3_train.py main main ; ... main ablate ;
                                         SPEC_FP_SHARE=0.2,0.46 python s3b_scaling.py ; python s3_train.py vendi main
  s3f closed-form correction model      python s3f_train_closedform.py
  s5  evaluation                         python s5b_closedform_real.py ; python s5_evaluate_real.py
                                         (Spec-PFN = mean of the mixed-prior and the closed-form correction models)
  s3d/s3e variants, chosen on DEV        python s3d_variants.py ; python s3e_prior_ensemble.py  (comparison of model variants)
  s6  phase diagram and applications     python s6_synthetic_and_apps.py phase|depth|dynamics|vendi
  s8  DINOv2 populations, n = 1,600     python s8_transfer_populations.py dino|feat|large; python s8b_transfer_eval.py feat|large
  s10 nonlinear shrinkage comparison     python s10_nonlinear_shrinkage.py real|dinov2|apps|synthetic|merge
                                         (nonlinear shrinkage and simulation-based inversion as comparison methods)
  s7  metrics -> figure_data.json        python s7_metrics.py
  s8c run time of one estimate          python s8c_timing.py
  s9  further analyses                  python s9_analyses.py -> results/analyses.json
  figures                                plot_from_json.py (Fig. 2-5), plot_method_figure.py (Fig. 1)
Several stages can run in two parallel processes (lock files coordinate s1 and s4)."""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [["s1_generate_prior.py", "main", "0", "30"], ["s1_generate_prior.py", "vendi", "0", "8"],
         ["s2_build_real_populations.py"], ["s2b_deep_features.py", "resnet"], ["s2b_deep_features.py", "resnet_train"],
         ["s2b_deep_features.py", "minilm"], ["s2b_deep_features.py", "dynamics"],
         ["s4_real_features.py"], ["s3c_prior_mixture.py"],
         ["s3_train.py", "main", "main"], ["s3_train.py", "main", "ablate"], ["s3b_scaling.py"], ["s3_train.py", "vendi", "main"],
         ["s3f_train_closedform.py"], ["s5b_closedform_real.py"], ["s5_evaluate_real.py"], ["s3d_variants.py"], ["s3e_prior_ensemble.py"],
         ["s6_synthetic_and_apps.py", "phase"], ["s6_synthetic_and_apps.py", "depth"], ["s6_synthetic_and_apps.py", "dynamics"],
         ["s6_synthetic_and_apps.py", "vendi"],
         ["s8_transfer_populations.py", "dino"], ["s8_transfer_populations.py", "feat"], ["s8_transfer_populations.py", "large"],
         ["s8b_transfer_eval.py", "feat"], ["s8b_transfer_eval.py", "large"],
         ["s10_nonlinear_shrinkage.py", "real"], ["s10_nonlinear_shrinkage.py", "dinov2"], ["s10_nonlinear_shrinkage.py", "apps"], ["s10_nonlinear_shrinkage.py", "synthetic"],
         ["s10_nonlinear_shrinkage.py", "merge"], ["s7_metrics.py"], ["s8c_timing.py"], ["s9_analyses.py"]]
if __name__ == "__main__":
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", SPEC_FP_SHARE="0.2,0.46")
    for st in STEPS:
        print(">>", " ".join(st), flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, st[0])] + st[1:], check=True, env=env, cwd=HERE)

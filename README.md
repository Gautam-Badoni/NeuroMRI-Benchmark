# NeuroMRI Benchmark

Research code for ten-class MRI classification using ViT, Swin, ConvNeXt and two ViT–ConvNeXt fusion variants. The comparison includes an equal-weight ViT and Swin probability ensemble. This software is for research only. The image groups do not establish patient independence.

## Data and environment

Obtain [NeuroMRI v1 by Sadman Sadik Khan](https://doi.org/10.17632/pkmft4d27w.1). Keep a single image representation for each experiment. Model inputs are padded to a square and resized to 224 pixels. Check the original dimensions before interpreting any resolution analysis. Use Python 3.12 with a compatible PyTorch and torchvision build. The recorded environment used NVIDIA PyTorch NGC 25.03 on one B200 MIG partition. Use only trusted local PyTorch checkpoints.

    python -m pip install -e . "timm==1.0.32"
    python -m neuromri devices
    python verify_model.py
    python test_analysis.py

## New experiment

For a new split, extract the source under data/Brain Disease and choose a single version. Check exclusions before training. Example settings below define a new split. Never substitute this split for a previous manifest without checking its digest.

    python -m neuromri prepare --root "data/Brain Disease" --out data/manifest.csv --seed 42
    for run in mig_vit vit_bs64 swin_base convnext_tiny vit_convnext vit_convnext_cbam; do
        python -m neuromri train --config "configs/b200_${run}.yaml" --device cuda --out "runs/b200_${run}" || break
    done

Both hybrids require the selected batch-16 ViT checkpoint from the same split. Model selection uses validation macro-F1. Do not choose new checkpoints or tune on the test results. See python -m neuromri evaluate --help and python -m neuromri.xai --help for inference on a new split.

## Original frozen experiment

Run from the original DGX repository with its data directory and six original best.pt files under runs/b200_*. Copy benchmark.py alongside the neuromri package. It checks the manifest digest and checkpoint epochs. Use the original version of the data tree.

    python benchmark.py
    python benchmark.py --confirm-final-test --device cuda

The first command verifies counts without inference. Optional files data/manifest.audit.json and data/manifest.excluded.csv provide rejection details. The second command writes a timestamped directory and a ZIP of CSV and JSON reports. It uses the six frozen models and averages the two transformer probabilities for the seventh configuration. It skips missing checkpoints, so verify all seven rows are present. It reports both directions of CBAM vs plain discordance, two-sided exact McNemar and a group sign-flip sensitivity analysis with 50,000 draws. The latter accounts for dependence within recorded groups, not unknown patient links. These follow-up comparisons are exploratory.

For the paired perturbation, only pixels with every channel below 0.02, connected by a four-neighbor path to the edge within the outer 16 pixels, change to 0.10 gray. Central pixels remain fixed. Compare all images and affected images separately. Dark pixels may contain anatomy. A changed prediction indicates sensitivity to this intervention and cannot identify pathology or prove source reliance. Use normal_blinded_review.csv to record plane and visible contour without predictions. Resolution in normal_manifest_dimensions.csv is native only if the input files were native.

## Analysis tools

- cost.py counts parameters and approximates dense forward FLOPs.
- check.py tests a reconstructed training support vector against high-precision logs. It requires original histories under runs/b200_*.
- roc.py and source_checks.py read predictions in runs/final_cbam_test_verified and runs/hybrid_cbam_val. ROC plotting uses NumPy 2 or later.
- verify_model.py checks registry defaults, parameter count and output shape without pretrained downloads.

No patient identities, MRI files, model weights or prediction files are needed to read this code. Keep all experiment outputs private.

# NeuroMRI Benchmark

Research code and split metadata for ten-class MRI classification. Image groups do not establish patient independence. These models have no clinical validation.

## Paper supplement

Download the [manifest](split/manifest.csv), [exclusion log](split/manifest.excluded.csv) and [split audit](split/manifest.audit.json) from the split directory using GitHub’s raw download button, or clone the repository. Keep the original CSV line endings. These files are derived from [NeuroMRI v1, Sadman Sadik Khan, CC BY 4.0](https://doi.org/10.17632/pkmft4d27w.1). We added image hashes, similarity groups, split assignments and reasons for exclusion. The repository omits MRI pixels, individual predictions and trained weights.

The manifest has 15,282 training, 3,275 validation and 3,275 test images. All 4,131 exclusions came from candidate similarity groups spanning multiple labels. Membership does not establish that images are duplicates.

Run these checks from the repository root after installing dependencies. No checkpoint is needed.

    python verify_split.py
    python source_checks.py --from-counts

The first command checks both CSV SHA-256 digests, group separation and class counts. The second recomputes two-sided Fisher tests for Normal images using published counts. Rows are JPEG and PNG. Columns are incorrect and correct. To recompute counts from your own exports, run python source_checks.py --runs runs with hybrid_cbam_val/predictions.csv and final_cbam_test_verified/predictions.csv under runs.

## Margin control

Download the original version 1 images and metadata.json. ROOT must contain Brain Disease/AD Mild/AD Mild 101.jpg. On Linux remove any trailing space in the Brain Disease folder name. Use the original 224 by 224 images, excluding __MACOSX. Replace ROOT and metadata.json with your paths.

    python appearance.py split/manifest.csv ROOT metadata.json margin_output

The script counts dark rows and columns from each edge, fits a depth-four class-balanced decision tree on the training split, and saves source counts and confusion matrices. Test balanced accuracy was 42.15%. A margin classifier measures information in image preparation. It cannot establish neural reliance. See benchmark.py for the separate paired border intervention.

For a fresh replay use python regenerate.py ROOT replay/manifest.csv and compare its SHA-256 with split/manifest.csv. This uses seed 42 and the original case-insensitive ordering. For the paper runs, copy the supplied split files into data without changing their bytes. Keep existing experiment files separate.

## Repeated training

Use python dgx_followup.py --train-repeats with the original seed-42 ViT and fusion run directories, histories and weights. Each new seed trains its own ViT before the two fusion variants. Use --confirm-final-test only for the frozen seed-42 comparison. For the paired figure extract paired_validation.csv into newres and run python seed_plot.py. Run python -m unittest test_analysis test_repeats for the statistical and summary tests.

## Data and environment

Obtain [NeuroMRI v1 by Sadman Sadik Khan](https://doi.org/10.17632/pkmft4d27w.1). Keep a single image representation for each experiment. Model inputs are padded to a square and resized to 224 pixels. Check the original dimensions before interpreting any resolution analysis. Use Python 3.12 with a compatible PyTorch and torchvision build. The recorded environment used NVIDIA PyTorch NGC 25.03 on one B200 MIG partition. Use only trusted local PyTorch checkpoints.

    python -m pip install -e . "timm==1.0.32"
    python -m neuromri devices
    python verify_model.py
    python test_analysis.py


## New experiment

For a clean run, place the image root under data/Brain Disease and copy the three supplied split files into data. Use a separate directory for new training.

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
- roc.py and source_checks.py read predictions in runs/final_cbam_test_verified and runs/hybrid_cbam_val. ROC plotting uses NumPy 2 or later.
- verify_model.py checks registry defaults, parameter count and output shape without pretrained downloads.

No patient identities, MRI files, model weights or prediction files are needed to read this code. Keep all experiment outputs private.

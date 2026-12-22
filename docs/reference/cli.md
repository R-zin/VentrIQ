# Command-line tools

Every script lives in `scripts/` and runs with `uv run python scripts/<name>.py`. The help
text below is generated from each script's `--help` output when the docs are built, so it
always matches the code.

| Script | Phase | Does |
|---|---|---|
| [`explore_dataset.py`](#explore-dataset) | 1 | Explore EchoNext, verify splits, plot label distributions |
| [`preprocess_ecg.py`](#preprocess-ecg) | 2 | Signal quality control (+ optional filtering) |
| [`build_dataset_manifest.py`](#build-dataset-manifest) | 3 | Build the reproducible dataset manifest |
| [`generate_ecg_images.py`](#generate-ecg-images) | 4 | Render a sample of ECG paper images |
| [`validate_pipeline.py`](#validate-pipeline) | 5 | Simulate phone photos, rectify, report PSNR/SSIM |
| [`convert_echonext_to_images.py`](#convert-echonext-to-images) | 6 | Build the CNN training image dataset |
| [`train_shd_classifier.py`](#train-shd-classifier) | 6 | Train MobileNetV3 |
| [`predict_shd.py`](#predict-shd) | 6 | Score user ECG images |

## explore_dataset { #explore-dataset }

<!-- cli-help: scripts/explore_dataset.py -->

## preprocess_ecg { #preprocess-ecg }

<!-- cli-help: scripts/preprocess_ecg.py -->

## build_dataset_manifest { #build-dataset-manifest }

<!-- cli-help: scripts/build_dataset_manifest.py -->

## generate_ecg_images { #generate-ecg-images }

<!-- cli-help: scripts/generate_ecg_images.py -->

## validate_pipeline { #validate-pipeline }

<!-- cli-help: scripts/validate_pipeline.py -->

## convert_echonext_to_images { #convert-echonext-to-images }

<!-- cli-help: scripts/convert_echonext_to_images.py -->

## train_shd_classifier { #train-shd-classifier }

<!-- cli-help: scripts/train_shd_classifier.py -->

## predict_shd { #predict-shd }

<!-- cli-help: scripts/predict_shd.py -->

# Pipeline overview

VentriQ is built as six phases. Each phase is a Python module in `src/`, a command-line script
in `scripts/`, and a set of tests. Each one can be run and checked on its own.

```mermaid
flowchart LR
    subgraph S["Signal side"]
        P1["1 Explore\nEchoNextDataset"] --> P2["2 Quality & filtering\nECGQualityEvaluator"]
        P2 --> P3["3 Manifest\nDatasetManifest, VentriQTorchDataset"]
    end
    subgraph I["Image side"]
        P4["4 Draw ECG paper\nECGPaperRenderer"] --> P5["5 Phone photo & rectify\nSmartphoneECGSimulator, DocumentRectifier"]
        P5 --> P6["6 Image dataset, MobileNetV3, prediction\nsrc.vision"]
    end
    P3 --> P4

    click P1 "phase-1-exploration/"
    click P2 "phase-2-preprocessing/"
    click P3 "phase-3-manifest/"
    click P4 "phase-4-rendering/"
    click P5 "phase-5-vision/"
    click P6 "phase-6-shd-classifier/"
```

## Run every phase in order

All commands work on the mock dataset out of the box. Point `--data-dir` at the real data
when you have it.

```bash
uv run python scripts/explore_dataset.py --report-dir reports/          # (1)!
uv run python scripts/preprocess_ecg.py --report-dir reports/           # (2)!
uv run python scripts/build_dataset_manifest.py --report-dir reports/   # (3)!
uv run python scripts/generate_ecg_images.py --report-dir reports/ --num-samples 15  # (4)!
uv run python scripts/validate_pipeline.py --report-dir reports/ --num-samples 5     # (5)!
uv run python scripts/convert_echonext_to_images.py --output-dir data/images/shd     # (6)!
```

1.  Creates a mock dataset in `data/raw/echonext/` if none exists, then writes the exploration
    report and plots.
2.  Runs quality control on each record and writes `reports/phase2_quality_report.md`.
3.  Writes the canonical `reports/dataset_manifest.json`.
4.  Draws a sample of ECG paper images into `data/synthetic/` (a demo of the renderer).
5.  Simulates phone photos, straightens them and measures how close they are to the original.
6.  Builds the full training image set. Then train with `scripts/train_shd_classifier.py`;
    see the [training guide](../guides/train-shd-model.md).

!!! tip "Click the numbers"
    The circled numbers in the code block above are clickable - they explain each command.

## Where things end up

| Path | Created by | Contents |
|---|---|---|
| `data/raw/echonext/` | you (or the mock generator) | EchoNext metadata CSV + waveform `.npy` files |
| `data/processed/quality_summary.json` | Phase 2 | Aggregate QC statistics |
| `reports/dataset_manifest.json` | Phase 3 | Every record, its labels and file checksums |
| `data/synthetic/` | Phase 4 | Demo ECG paper images + `image_manifest.csv` |
| `data/images/shd/` | Phase 6 | Training images + `image_manifest.csv` + `conversion_config.json` |
| `models/<name>/` | Phase 6 | `best.pt` checkpoint + `training_summary.json` |
| `reports/*.md`, `reports/figures/` | Phases 1-5 | Human-readable reports and figures |

`data/` and `models/` are git-ignored, so patient data and large files never get committed.

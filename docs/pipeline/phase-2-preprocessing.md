# Phase 2 - Check signal quality

**Goal:** find ECGs with broken or noisy leads and offer optional, carefully controlled
filtering - without damaging the waveforms EchoNext already cleaned.

!!! important "EchoNext is already pre-processed"
    The released waveforms are already median-filtered, clipped at the 0.1st/99.9th
    percentiles and z-score standardized. VentriQ therefore **does not filter or normalize
    by default**. Those steps exist for experiments only and are switched off in
    `configs/preprocessing.yaml`.

## Quality checks

| Check | Flags a lead when... | Default |
|---|---|---|
| Flatline | its variance stays below a tiny value for 0.5 s (disconnected electrode) | variance < 1e-5 |
| Clipping | it sits at its min/max for many samples in a row (signal hit the rail) | ≥ 8 samples |
| Low SNR | QRS power is too weak compared with the noise floor | < -3 dB |
| Record rejection | too many leads are faulty | > 2 faulty leads |

## Run it

=== "Command line"

    ```bash
    uv run python scripts/preprocess_ecg.py --report-dir reports/
    # experiments only:
    uv run python scripts/preprocess_ecg.py --apply-filter --apply-norm
    ```

=== "Python"

    ```python
    from src.data import EchoNextDataset
    from src.preprocessing import ECGQualityEvaluator, ECGSignalPreprocessor

    ecg = EchoNextDataset("data/raw/echonext").get_waveform(0)

    report = ECGQualityEvaluator().evaluate(ecg)
    print(report.is_usable, report.flatline_leads, report.overall_snr_db)

    pre = ECGSignalPreprocessor(config_path="configs/preprocessing.yaml")
    out = pre.process(ecg)
    out.original      # untouched waveform
    out.final         # what downstream code should use
    out.quality_report
    ```

## Outputs

`reports/phase2_quality_report.md` and `data/processed/quality_summary.json`.

![Lead quality distribution](../assets/figures/lead_quality_distribution.png){ loading=lazy }

??? example "Filtering comparison (experimental)"
    ![Filtering comparison](../assets/figures/filtering_comparison.png){ loading=lazy }

    Filters are zero-phase Butterworth (`sosfiltfilt`), so peaks don't shift in time.

## Good to know

??? info "Four separate stages are kept"
    `ProcessedECG` keeps `original`, `quality_checked`, `filtered`, `normalized` and `final`
    separately, so you can always see exactly what changed.

??? info "No test-set leakage in normalization"
    Global z-score normalization takes `train_mean` / `train_std` from the training split
    only. Never compute them on validation or test data.

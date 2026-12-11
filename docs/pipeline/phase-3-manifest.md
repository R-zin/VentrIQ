# Phase 3 - Build a reproducible manifest

**Goal:** one auditable catalogue of every ECG the project uses, so any experiment can be
traced back to exact files and records.

## What's in the manifest

Each ECG becomes an immutable `ECGRecord`:

| Field | Example | Meaning |
|---|---|---|
| `record_id` | `ECHONEXT_train_000042` | Stable global ID |
| `patient_key` | `P01017` | Patient identifier (used for leakage checks) |
| `split` | `train` | Official split |
| `waveform_ref` | `("train", 42)` | Which `.npy` file and row to read |
| `lvef_target` | `38.5` | LVEF in % (or `None`) |
| `lvef_lte_45_label` | `1` | LVEF ≤ 45% |
| `shd_label` | `1` | Structural heart disease flag |
| `quality_flags` | `{...}` | Optional Phase 2 QC results |

The `DatasetManifest` around them also stores **SHA-256 checksums** of the source files,
per-split counts, why records were excluded, label statistics and the software versions
used.

## Run it

=== "Command line"

    ```bash
    uv run python scripts/build_dataset_manifest.py --report-dir reports/
    # with quality control and only records that have an LVEF value:
    uv run python scripts/build_dataset_manifest.py --run-qc --exclude-missing-lvef
    ```

=== "Python"

    ```python
    from torch.utils.data import DataLoader
    from src.data import VentriQTorchDataset, ventriq_worker_init_fn

    ds = VentriQTorchDataset.from_manifest("reports/dataset_manifest.json", split="train")
    loader = DataLoader(ds, batch_size=64, num_workers=4, worker_init_fn=ventriq_worker_init_fn)
    batch = next(iter(loader))
    batch["waveform"].shape   # (64, 12, 2500)
    batch["shd"]              # 0/1, or -1 if missing
    ```

## Patient-safe cross-validation

`PatientGroupKFold` and `StratifiedPatientKFold` build folds where every ECG from the
same patient stays in the same fold. `verify_patient_isolation()` raises
`PatientLeakageError` if a patient appears in two partitions.

!!! success "Why it matters"
    If the same patient's ECGs end up in both training and testing, a model can look
    great by recognising the *person* rather than the *disease*.

## Outputs

`reports/dataset_manifest.json` and `reports/phase3_manifest_report.md`. You can pass the
manifest to the Phase 6 converter with `--manifest-path`, for example to use only QC-passed records.

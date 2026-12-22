# Phase 1 - Explore the dataset

**Goal:** open EchoNext safely, understand what's in it, and prove that the official splits
don't leak patients between train, validation and test.

## What it does

- **Loads data without filling your RAM.** The waveform files are several gigabytes. VentriQ
  memory-maps them (`mmap_mode="r"`), so it only reads the slices it needs.
- **Checks alignment.** Each metadata row must line up with exactly one waveform in its
  split's `.npy` file.
- **Checks patient isolation.** No patient may appear in more than one of train/val/test.
- **Summarizes labels.** LVEF distribution, the share with LVEF ≤ 45% and ≤ 35%, and the SHD rate.

## Run it

=== "Command line"

    ```bash
    uv run python scripts/explore_dataset.py --report-dir reports/
    ```

=== "Python"

    ```python
    from src.data import EchoNextDataset

    ds = EchoNextDataset("data/raw/echonext", split="train")
    ecg = ds.get_waveform(0)            # numpy array, shape (2500, 12)
    print(ds.get_lvef(0), ds.get_lvef_flag(0))
    print(ds.verify_patient_isolation()["is_leak_free"])
    print(ds.summarize()["binary_flags"])
    ```

## Outputs

`reports/phase1_exploration_report.md` plus these figures:

<figure markdown>
  ![LVEF distribution](../assets/figures/lvef_distribution.png){ loading=lazy }
  <figcaption>Distribution of LVEF values across the dataset.</figcaption>
</figure>

??? example "More figures"
    ![Split distribution](../assets/figures/split_distribution.png){ loading=lazy }

    ![Representative ECGs](../assets/figures/representative_ecgs.png){ loading=lazy }

## Good to know

??? info "Array shapes"
    Official files store `(N, 1, 2500, 12)`. `get_waveform()` always returns `(2500, 12)`,
    or `(12, 2500)` with `channels_first=True`.

??? info "Mock data"
    `create_mock_echonext_dataset()` writes a small, schema-identical fake dataset. The
    exploration script calls it automatically when no metadata CSV is found. It powers the
    tests and CI.

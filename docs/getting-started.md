# Getting started

This page takes you from zero to a trained (toy) model in about five minutes, using a
**synthetic mock dataset** that VentriQ generates for you. No real patient data is needed.

## 1. Install

VentriQ uses [uv](https://docs.astral.sh/uv/) to manage Python and its dependencies.

=== ":material-apple: macOS / :material-linux: Linux"

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    git clone https://github.com/R-zin/VentrIQ.git
    cd VentrIQ
    uv sync
    ```

=== ":material-microsoft-windows: Windows (PowerShell)"

    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    git clone https://github.com/R-zin/VentrIQ.git
    cd VentrIQ
    uv sync
    ```

!!! tip "Python version"
    The project needs Python 3.12 or newer. `uv sync` downloads a suitable Python
    automatically if you don't have one.

## 2. Check that everything works

```bash
uv run pytest -q
```

You should see all tests pass. They run on tiny synthetic data, so they take well under a minute.

## 3. Run the pipeline on mock data

Follow the steps in order. Tick them off as you go - the checkboxes are just for you.

- [ ] **Explore** - creates a mock EchoNext dataset in `data/raw/echonext/` if none exists.
  ```bash
  uv run python scripts/explore_dataset.py --report-dir reports/
  ```
- [ ] **Convert ECGs into images** - a small sample per split keeps this quick.
  ```bash
  uv run python scripts/convert_echonext_to_images.py --output-dir data/images/shd --max-per-split 20 --num-workers 2
  ```
- [ ] **Train a tiny model** - one epoch of the small MobileNetV3 on CPU.
  ```bash
  uv run python scripts/train_shd_classifier.py --image-dir data/images/shd --output-dir models/demo --arch small --epochs 1 --batch-size 8 --num-workers 0 --image-size 320 224
  ```
- [ ] **Predict** on one of the generated test images.
  ```bash
  uv run python scripts/predict_shd.py data/images/shd/test/*_v0.jpg --checkpoint models/demo/best.pt
  ```

!!! note "Don't expect good accuracy on mock data"
    The mock dataset's labels are random with respect to its waveforms, so the model has
    nothing real to learn - you'll see AUROC near 0.5. The point of this walkthrough is to
    check that every stage runs. Real results need the real EchoNext data.

## 4. Use the real EchoNext dataset

EchoNext is distributed by PhysioNet under a credentialed data-use agreement. Once you have
access, place the files like this:

```text
data/raw/echonext/
├── EchoNext_metadata_100k.csv
├── EchoNext_train_waveforms.npy      # shape (N, 1, 2500, 12), memory-mapped
├── EchoNext_val_waveforms.npy
└── EchoNext_test_waveforms.npy
```

Then follow the [training guide](guides/train-shd-model.md).

!!! danger "Never commit patient data"
    `data/`, `models/` and `*.npy` files are git-ignored. Keep it that way.

## 5. Browse these docs locally

```bash
uv sync --group docs
uv run mkdocs serve
```

Then open <http://127.0.0.1:8000>. Pages reload as you edit them.

## What next?

<div class="grid cards" markdown>

-   [:material-heart-flash: **ECG primer**](concepts/ecg-primer.md) - the medical background in plain words
-   [:material-sitemap: **How it works**](concepts/how-it-works.md) - the machine-learning idea
-   [:material-pipe: **Pipeline tour**](pipeline/index.md) - what each phase does
-   [:material-help-circle: **Troubleshooting**](guides/troubleshooting.md) - common problems

</div>

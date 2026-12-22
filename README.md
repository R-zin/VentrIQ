# VentriQ

[![CI Pipeline](https://github.com/R-zin/VentrIQ/actions/workflows/ci.yml/badge.svg)](https://github.com/R-zin/VentrIQ/actions/workflows/ci.yml)
[![Docs](https://github.com/R-zin/VentrIQ/actions/workflows/docs.yml/badge.svg)](https://r-zin.github.io/VentrIQ/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

**Spot structural heart disease from a photo of a paper ECG.**

VentriQ turns the 100,000 digital 12-lead ECGs of the [EchoNext](https://physionet.org/) dataset into
realistic ECG-paper images and phone photos, trains a lightweight **MobileNetV3** on them, and then
scores ECG images supplied by a user.

> [!WARNING]
> Research software, not a medical device. Predictions are not clinically validated and must not be
> used for diagnosis or treatment.

## :book: Documentation

**[r-zin.github.io/VentrIQ](https://r-zin.github.io/VentrIQ/)** is the interactive documentation site. It has search,
clickable pipeline diagrams, an ECG-paper calculator, tooltips for medical terms, step-by-step guides and a full API reference.

| I want to... | Go to |
|---|---|
| Run everything on my laptop in 5 minutes | [Getting started](docs/getting-started.md) |
| Understand ECGs, LVEF and SHD | [ECG primer](docs/concepts/ecg-primer.md) |
| Understand the machine-learning idea | [How it works](docs/concepts/how-it-works.md) |
| Train a model on EchoNext | [Training guide](docs/guides/train-shd-model.md) |
| Score an ECG photo | [Prediction guide](docs/guides/predict-from-photo.md) |
| See every script option | [CLI reference](docs/reference/cli.md) |

To browse the docs locally with live reload:

```bash
uv sync --group docs && uv run mkdocs serve
```

## How it works

```mermaid
flowchart LR
    A[("EchoNext\ndigital ECGs\n+ echo labels")] --> B["Draw on\nECG paper"]
    B --> C["Simulate a\nphone photo"]
    C --> D["Straighten &\nclean up"]
    D --> E{{"MobileNetV3"}}
    E --> F(["SHD\nprobability"])
    U["User's ECG photo"] -.-> D
```

User photos and training images go through **the same clean-up step**, so the model always sees
images like the ones it learned from.

| Phase | What it does | Script |
|---|---|---|
| 1 | Load EchoNext, check for patient leaks between splits | `explore_dataset.py` |
| 2 | Flag flat, clipped or noisy leads | `preprocess_ecg.py` |
| 3 | Build a reproducible, checksummed dataset manifest | `build_dataset_manifest.py` |
| 4 | Render ECGs on standard 25 mm/s, 10 mm/mV grid paper | `generate_ecg_images.py` |
| 5 | Simulate phone photos and rectify them | `validate_pipeline.py` |
| 6 | Build the image dataset, train MobileNetV3, predict SHD | `convert_echonext_to_images.py`, `train_shd_classifier.py`, `predict_shd.py` |

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Everything below runs on an auto-generated **mock dataset**,
so no patient data is needed.

```bash
git clone https://github.com/R-zin/VentrIQ.git && cd VentrIQ
uv sync
uv run python scripts/explore_dataset.py --report-dir reports/
uv run python scripts/convert_echonext_to_images.py --output-dir data/images/shd --max-per-split 20
uv run python scripts/train_shd_classifier.py --image-dir data/images/shd --output-dir models/demo --arch small --epochs 1 --num-workers 0
uv run python scripts/predict_shd.py data/images/shd/test/*_v0.jpg --checkpoint models/demo/best.pt
```

With the real EchoNext data in `data/raw/echonext/`, follow the [training guide](docs/guides/train-shd-model.md).

## Development

```bash
uv run pytest --cov=src --cov-fail-under=85   # tests
uv run ruff check src scripts tests            # lint
uv run mypy src                                # types
uv run mkdocs build --strict                   # docs (after: uv sync --group docs)
```

See [Contributing & quality gates](docs/development/contributing.md) for the repository layout and documentation conventions.
Generated reports from each phase are in [`reports/`](reports/), and the original engineering plans are in [`docs/PHASE_PLANS.md`](docs/PHASE_PLANS.md).

## License

See [LICENSE](LICENSE).

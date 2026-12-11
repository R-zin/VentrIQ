# Train an SHD model

A step-by-step recipe for training MobileNetV3 on the real EchoNext data. Each step lists
how long it takes and what you should see.

## Before you start

- [ ] EchoNext files are in `data/raw/echonext/` (see [Getting started](../getting-started.md#4-use-the-real-echonext-dataset))
- [ ] `uv sync` has been run
- [ ] About **20 GB of free disk** for one image per record
- [ ] A GPU is strongly recommended for training (CUDA or Apple Silicon `mps`); CPU works for tiny tests

## Step 1 - Convert waveforms into images

```bash
uv run python scripts/convert_echonext_to_images.py \
  --data-dir data/raw/echonext \
  --output-dir data/images/shd \
  --num-workers 8 # (1)!
```

1.  Use about one worker per CPU core. Progress is logged every 500 images. If it's
    interrupted, run the same command again: finished images are skipped.

**You should see** a table of image counts per split and label at the end, and
`data/images/shd/` containing `train/`, `val/`, `test/`, `image_manifest.csv` and
`conversion_config.json`.

??? tip "Useful options"
    | Option | When to use it |
    |---|---|
    | `--max-per-split 2000` | Quick experiment on a random subset |
    | `--variants-per-record 2` | Two differently-styled images per ECG (more augmentation, 2x disk) |
    | `--photo-mix none=0.3,mild=0.4,moderate=0.3` | More phone-photo-like training images |
    | `--manifest-path reports/dataset_manifest.json` | Use a QC-filtered Phase 3 manifest |
    | `--label lvef_lte_45` | Keep records labelled for reduced LVEF instead of SHD |
    | `--format png` | Lossless images (about 4x bigger) |

    See every option in the [CLI reference](../reference/cli.md#convert-echonext-to-images).

!!! tip "Look before you train"
    Open a few images from `data/images/shd/train/` - this is exactly what the model will see.

## Step 2 - Train

```bash
uv run python scripts/train_shd_classifier.py \
  --image-dir data/images/shd \
  --output-dir models/shd_mobilenetv3 \
  --arch large --pretrained \
  --epochs 20 --batch-size 32 --num-workers 8
```

**You should see** one log line per epoch, like:

```text
epoch 3 | train_loss 0.5412 | val_loss 0.5630 | val_auroc 0.8012 | 412s
```

Training stops early if validation AUROC hasn't improved for 5 epochs (`--patience`).

??? info "What happens under the hood"
    - **Loss:** binary cross-entropy, with positives weighted by `#negatives / #positives` to
      counter class imbalance.
    - **Optimizer:** AdamW + one-cycle learning-rate schedule.
    - **Model selection:** the epoch with the best validation AUROC is saved to `best.pt`.
    - **Threshold:** the Youden-optimal probability cut-off on validation is stored in the checkpoint.
    - **Test set:** evaluated **once**, with the best checkpoint, at the very end.

??? tip "Tuning knobs"
    | Option | Default | Try |
    |---|---|---|
    | `--arch` | `large` | `small` for speed |
    | `--image-size W H` | `640 448` | `800 544` for finer detail, `480 336` for speed |
    | `--lr` | `1e-3` | `3e-4` if training is unstable |
    | `--batch-size` | `32` | as large as GPU memory allows |
    | `--pretrained` | off | **on** - ImageNet weights help a lot |

## Step 3 - Read the results

`models/shd_mobilenetv3/training_summary.json` contains every epoch's validation metrics and
the final test metrics:

```json
{
  "best_epoch": 9,
  "checkpoint": "models/shd_mobilenetv3/best.pt",
  "test": {"auroc": 0.0, "auprc": 0.0, "sensitivity": 0.0, "specificity": 0.0, "threshold": 0.0}
}
```

(The numbers above are placeholders. Your values depend on the data and settings.)

!!! question "What's a good AUROC?"
    0.5 means the model is guessing. Published ECG-based SHD models typically report AUROCs in the
    0.8s on signal data. Expect an image model to be somewhat lower, because drawing and
    photographing loses detail. Compare against a signal-based baseline before drawing conclusions.

## Step 4 - Use the model

Continue with [Predict from an ECG photo](predict-from-photo.md).

## Doing it from Python

```python
from src.vision import (
    ImageConversionConfig, convert_echonext_to_images,
    TrainingConfig, train_classifier, load_conversion_config,
)

convert_echonext_to_images(
    "data/raw/echonext", "data/images/shd",
    ImageConversionConfig(variants_per_record=1), num_workers=8,
)
summary = train_classifier(
    TrainingConfig(image_dir="data/images/shd", output_dir="models/shd", arch="large"),
    load_conversion_config("data/images/shd").canonicalization,
)
print(summary["test"])
```

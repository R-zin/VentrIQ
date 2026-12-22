# Troubleshooting & FAQ

Click a question to expand it.

## Setup

??? failure "`ModuleNotFoundError: No module named 'src'`"
    Run scripts from the repository root with `uv run python scripts/<name>.py`. The
    scripts add the project root to `sys.path` themselves. In your own code or notebooks,
    start Python from the repository root, or set `PYTHONPATH=.`.

??? failure "`EchoNext metadata CSV not found`"
    The loader looks for `EchoNext_metadata_100k.csv` (or `echonext_metadata_100k.csv`)
    directly inside `--data-dir`. Check the [expected layout](../getting-started.md#4-use-the-real-echonext-dataset).

??? failure "`No waveform .npy file found for split 'train'`"
    Waveform files must be named `EchoNext_{split}_waveforms.npy` (or `echonext_...` /
    `{split}_waveforms.npy`) and sit next to the metadata CSV.

## Conversion

??? question "Conversion is slow - how do I speed it up?"
    - Increase `--num-workers` (one per CPU core).
    - Reduce the phone-photo share, which is the slowest part: `--photo-mix none=0.7,mild=0.3`.
    - Try a subset first with `--max-per-split 2000`.

??? question "It crashed halfway - do I have to start over?"
    No. Run the same command again: existing images are reused, and images are written
    atomically, so there are no corrupt files. Add `--overwrite` only if you changed
    settings and want everything regenerated.

??? question "I'm running out of disk space"
    Use `--canonical-size 640 434` and/or `--jpeg-quality 85`. Keep
    `--variants-per-record 1`. If you change `--canonical-size`, re-train - checkpoints
    remember the size they were trained with.

## Training

??? question "Validation AUROC stays at 0.5"
    - On **mock data** this is expected: the labels are random.
    - On real data, check that `--pretrained` is set, the learning rate isn't too high, and
      the images in `data/images/shd/train/` actually look like ECGs.

??? failure "CUDA out of memory"
    Lower `--batch-size`, use `--arch small`, or reduce `--image-size` (e.g. `480 336`).

??? failure "`--pretrained` fails to download weights"
    torchvision downloads ImageNet weights on first use, which needs internet access.
    Pre-download them on a connected machine, or train without `--pretrained`.

## Prediction

??? question "Every image gets the same probability"
    The model probably didn't learn anything (e.g. trained on mock data or for too few steps).
    Check `training_summary.json` - validation AUROC should be well above 0.5.

??? question "A clear photo gets a strange prediction"
    Save the canonical view with `--save-canonical` and look at it. If the page is cropped
    or skewed, retake the photo with more background around the paper, or try
    `--rectify never` for already-cropped scans.

## General

??? question "Can I predict reduced LVEF instead of SHD?"
    Yes. Use `--label lvef_lte_45` when both converting and training.

??? question "Is it safe to share the generated images?"
    The images contain no identifiers, but they are still derived from patient data covered
    by the EchoNext data-use agreement. Treat them like the original dataset.

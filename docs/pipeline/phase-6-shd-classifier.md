# Phase 6 - Images & MobileNetV3

**Goal:** convert EchoNext into a labelled image dataset, train a MobileNetV3 to predict
structural heart disease, and score images that users supply.

```mermaid
flowchart LR
    N[("EchoNext\n.npy + labels")] -->|"① convert"| D[("images +\nmanifest")]
    D -->|"② train"| K[("best.pt")]
    U["User photo\nor scan"] -->|"③ canonicalize\n(same settings)"| PR{{"SHDPredictor"}}
    K --> PR
    PR --> O(["SHD probability\n+ yes/no"])

    click N "../phase-1-exploration/" "Phase 1: the dataset"
    click D "../../concepts/how-it-works/" "How images are made"
    click K "../../guides/train-shd-model/" "Training guide"
    click PR "../../guides/predict-from-photo/" "Prediction guide"
    click O "../../guides/predict-from-photo/#reading-the-result" "Reading the result"
```

Each image is made in four steps: **random style → draw paper → (maybe) fake a phone photo →
canonicalize**. User photos go through the *same* canonicalize step, using settings stored in
`best.pt`. [Why that matters :material-arrow-right:](../concepts/how-it-works.md#the-trick-one-shared-clean-up-step)

## Building blocks

| Module | Main pieces | Job |
|---|---|---|
| `src/vision/conversion.py` | `ImageConversionConfig`, `ECGImageConverter`, `convert_echonext_to_images` | Waveforms → images + manifest |
| `src/vision/canonical.py` | `ECGImageCanonicalizer` | The shared clean-up step |
| `src/vision/dataset.py` | `ECGImageDataset`, `build_image_transform` | Feed images to PyTorch |
| `src/vision/model.py` | `build_mobilenet_v3` | MobileNetV3 small/large, 1 output |
| `src/vision/training.py` | `train_classifier`, metrics | Train, select, evaluate |
| `src/vision/inference.py` | `SHDPredictor` | Score user images |

## The image manifest

Every converted image gets one row in `image_manifest.csv`:

| Column | Example |
|---|---|
| `image_path` | `train/ECHONEXT_train_000042_v0.jpg` |
| `record_id`, `patient_key`, `split`, `variant` | traceability |
| `shd_flag`, `lvef_value`, `lvef_lte_45_flag` | labels |
| `grid_style`, `line_width_px`, `amplitude_scale_mm_per_unit`, `photo_preset` | the random style used |

`conversion_config.json` next to it records every setting, so the dataset can be rebuilt exactly.

## Cost at full scale

| | Per image | Full EchoNext (~100k records) |
|---|---|---|
| Conversion time | ~0.5 s (clean) - ~1.5 s (photo), single core | ~2-4 h with 8 workers |
| Disk (JPEG q90, 800x543) | ~170 KB | ~17 GB per variant |

The conversion is **resumable**: stop it any time and run the same command again. Finished
images are skipped, and files are written atomically, so you never get half-written images.

## Next steps

- [:material-school: Train a model step by step](../guides/train-shd-model.md)
- [:material-cellphone: Predict from a photo](../guides/predict-from-photo.md)
- [:material-api: `src.vision` API reference](../reference/api/vision.md)

# Configuration files

The YAML files in `configs/` control Phases 2, 4 and 5. Each file is shown below exactly as
it is in the repository; the snippets are pulled in at build time. Phase 6 settings are
command-line options, and the values actually used are saved to `conversion_config.json`
and inside each model checkpoint.

## Preprocessing { #preprocessing }

Quality-control thresholds, plus optional filtering and normalization, which are **off by
default** because EchoNext is already pre-processed.

??? example "configs/preprocessing.yaml"
    ```yaml
    --8<-- "configs/preprocessing.yaml"
    ```

## Rendering { #rendering }

ECG paper geometry, amplitude scaling, trace and grid appearance.

??? example "configs/rendering.yaml"
    ```yaml
    --8<-- "configs/rendering.yaml"
    ```

## Augmentation { #augmentation }

Phone-photo distortion presets: `clean`, `mild`, `moderate`, `severe`.

??? example "configs/augmentation.yaml"
    ```yaml
    --8<-- "configs/augmentation.yaml"
    ```

## Phase 6 conversion settings

These are fields of [`ImageConversionConfig`](api/vision.md#src.vision.conversion.ImageConversionConfig);
most are also exposed as CLI flags.

| Field | Default | CLI flag | Meaning |
|---|---|---|---|
| `dpi` | `100` | `--dpi` | Resolution the paper is drawn at before photo simulation |
| `canonical_size` | `(800, 543)` | `--canonical-size W H` | Size images are stored at (and the size user photos are canonicalized to) |
| `image_format` | `jpg` | `--format` | `jpg` or `png` |
| `jpeg_quality` | `90` | `--jpeg-quality` | JPEG quality |
| `variants_per_record` | `1` | `--variants-per-record` | Independently styled images per ECG |
| `grid_style_weights` | pink .45, red .25, gray .15, green .05, none .10 | - | How often each grid style is drawn |
| `line_width_range` | `(1.0, 2.0)` | - | Trace thickness range (px) |
| `amplitude_scale_range` | `(4.5, 8.0)` | - | mm per z-score unit range |
| `photo_preset_weights` | none .5, mild .3, moderate .2 | `--photo-mix` | Phone-photo simulation mix |
| `enhance` | `true` | `--no-enhance` | Illumination normalization + CLAHE |
| `seed` | `42` | `--seed` | Root of all randomness |

# Phase 4 - Draw ECG paper

**Goal:** turn a digital 12-lead ECG into an image that looks like a standard clinical printout.

<figure markdown>
  ![Rendered ECG paper](../assets/figures/rendered_ecg_sample.png){ loading=lazy }
  <figcaption>A rendered ECG: pink millimetre grid, 3x4 lead layout, lead II rhythm strip and calibration pulses.</figcaption>
</figure>

## The layout

```text
| I    (0-2.5 s) | aVR (2.5-5 s) | V1 (5-7.5 s) | V4 (7.5-10 s) |
| II   (0-2.5 s) | aVL (2.5-5 s) | V2 (5-7.5 s) | V5 (7.5-10 s) |
| III  (0-2.5 s) | aVF (2.5-5 s) | V3 (5-7.5 s) | V6 (7.5-10 s) |
| II rhythm strip ------------------------------- (0-10 s)     |
```

Paper is 280 x 190 mm at 25 mm/s and 10 mm/mV. Other layouts (`3x4`, `12x1`, `6x2`) and grid
styles (`standard_pink`, `classic_red`, `subtle_gray`, `clinical_green`, `no_grid`) are
supported. Try the [interactive paper calculator](../concepts/ecg-primer.md#try-it-ecg-paper-calculator)
to get a feel for the scale.

## Run it

=== "Command line"

    ```bash
    uv run python scripts/generate_ecg_images.py --report-dir reports/ --num-samples 15
    ```

=== "Python"

    ```python
    from src.data import EchoNextDataset
    from src.rendering import ECGPaperRenderer, ECGLayoutConfig, GridConfig

    ecg = EchoNextDataset("data/raw/echonext").get_waveform(0)
    renderer = ECGPaperRenderer(ECGLayoutConfig(dpi=150, grid=GridConfig.from_preset("classic_red")))
    image = renderer.render(ecg)
    image.save("my_ecg.png")
    tensor = image.to_tensor()     # (3, H, W) float in [0, 1]
    ```

=== "As a PyTorch transform"

    ```python
    from src.data import VentriQTorchDataset
    from src.rendering import ECGPaperRenderer

    ds = VentriQTorchDataset(root="data/raw/echonext", transform=ECGPaperRenderer())
    ds[0]["waveform"].shape        # (3, 1122, 1654) - an image, rendered on the fly
    ```

!!! note "Demo script vs training conversion"
    `generate_ecg_images.py` renders a small, fixed-style sample with record details in the
    header, for inspection. To build **training data**, use the Phase 6 converter: it
    randomizes the style and never prints identifiers.

## Good to know

??? info "Amplitude units"
    EchoNext values are standard deviations, not millivolts. With `input_units: zscore` the
    renderer maps 1 SD to `amplitude_scale_mm_per_unit` millimetres (default 6 mm). This keeps
    ±2.5 SD within a 38 mm row.

??? info "Speed"
    The background grid is cached per renderer, so drawing one ECG takes about 0.05-0.1 s.
    Settings live in [`configs/rendering.yaml`](../reference/configuration.md#rendering).

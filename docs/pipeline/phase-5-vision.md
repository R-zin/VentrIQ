# Phase 5 - Simulate & fix phone photos

**Goal:** make clean printouts look like real phone photos, and build the tools that undo
those distortions on a real user's photo.

![Vision pipeline stages](../assets/figures/vision_pipeline_stages.png){ loading=lazy }

## Two halves

=== ":material-camera: Simulate a photo"

    `SmartphoneECGSimulator` applies, in order:

    1. **Page curl** - the paper bends slightly.
    2. **Camera tilt** - yaw, pitch and roll via a 3D perspective projection, with the true
       corner positions recorded.
    3. **Uneven lighting** - vignetting and light gradients.
    4. **Cast shadow** - a hand or phone shadow with soft edges.
    5. **Glare** - a bright reflection hotspot.
    6. **Blur, sensor noise and JPEG compression.**

    | Preset | Tilt | Shadows | Glare | Use |
    |---|---|---|---|---|
    | `clean` | none | none | none | reference |
    | `mild` | ±6° | light | no | careful photo |
    | `moderate` | ±14° | medium | yes | typical handheld photo |
    | `severe` | ±20° | strong | strong | stress testing |

=== ":material-auto-fix: Fix a photo"

    1. **Find the paper** - `detect_document_corners` separates bright paper from the
       background and finds its four corners.
    2. **Straighten it** - `rectify_document` warps those corners back to a 280:190 rectangle.
    3. **Even out the light** - `normalize_illumination` divides by an estimated background,
       which removes shadows.
    4. **Boost contrast** - CLAHE makes faint traces and grid lines visible again.

## Run it

=== "Command line"

    ```bash
    uv run python scripts/validate_pipeline.py --report-dir reports/ --num-samples 5 --severity moderate
    ```

=== "Python"

    ```python
    from src.rendering import ECGPaperRenderer, SmartphoneECGSimulator, DistortionConfig
    from src.preprocessing import DocumentRectifier, ECGImageEnhancer

    paper = ECGPaperRenderer().render(ecg)
    photo = SmartphoneECGSimulator(DistortionConfig.from_preset("moderate"), seed=0).simulate(paper)
    fixed = DocumentRectifier()(photo.image).image
    clean = ECGImageEnhancer()(fixed)
    ```

## Outputs

`reports/phase5_vision_report.md` with PSNR / SSIM between rectified photos and the
original paper, plus the stage comparison figure above.

!!! info "Pure NumPy, SciPy and Pillow"
    No OpenCV. Homographies use Pillow's perspective transform, and edges and filters use
    `scipy.ndimage`, so installation is painless on every OS.

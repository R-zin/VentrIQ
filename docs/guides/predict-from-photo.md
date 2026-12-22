# Predict from an ECG photo

Once you have a trained checkpoint (`best.pt`), you can score any image of a standard 12-lead
ECG printout.

!!! warning "Research use only"
    A prediction is not a diagnosis. Never use VentriQ output to make medical decisions.

## Taking a good photo

<div class="grid cards" markdown>

-   :material-check-circle:{ .lg } **Do**

    ---

    - Fit the whole page in the frame, with a little background visible around it
    - Use a dark or contrasting surface behind the paper
    - Shoot from roughly straight above
    - Use even light

-   :material-close-circle:{ .lg } **Avoid**

    ---

    - Cutting off edges of the page
    - Strong glare or flash reflections
    - Heavily crumpled paper
    - Non-standard layouts (VentriQ expects 3x4 + rhythm strip)

</div>

## Score images

=== "Command line"

    ```bash
    uv run python scripts/predict_shd.py photo1.jpg scan2.png \
      --checkpoint models/shd_mobilenetv3/best.pt
    ```

    Output is one JSON line per image:

    ```json
    {"source": "photo1.jpg", "label": "shd", "probability": 0.734, "threshold": 0.41, "predicted_label": 1}
    ```

=== "Python"

    ```python
    from src.vision import SHDPredictor

    predictor = SHDPredictor.from_checkpoint("models/shd_mobilenetv3/best.pt")
    for result in predictor.predict(["photo1.jpg", "scan2.png"]):
        print(result.source, f"{result.probability:.1%}", result.predicted_label)
    ```

    `predict()` also accepts PIL images and NumPy arrays.

## Reading the result

| Field | Meaning |
|---|---|
| `probability` | The model's estimated probability (0-1) of moderate-or-greater SHD |
| `threshold` | The cut-off chosen on the validation set during training |
| `predicted_label` | `1` if `probability >= threshold`, else `0` |

## See what the model sees

If a prediction looks wrong, check how the photo was cleaned up:

```bash
uv run python scripts/predict_shd.py photo1.jpg --checkpoint models/shd_mobilenetv3/best.pt --save-canonical debug/
```

`debug/photo1_canonical.png` is the exact image fed to the network. It should show the
whole ECG page, upright and evenly lit.

??? tip "Controlling paper detection with `--rectify`"
    | Value | Behaviour | Use for |
    |---|---|---|
    | `auto` (default) | Straighten only if the paper is confidently detected | Most photos |
    | `always` | Always use the detector's corners | Photos where auto-detection gives up |
    | `never` | Skip detection; just resize | Flat scans, PDFs and screenshots already cropped to the page |

??? tip "Changing the threshold"
    `--threshold 0.3` flags more ECGs (higher sensitivity, more false alarms), and
    `--threshold 0.7` flags fewer. Pick the trade-off on the validation set, not the test set.

# Python API

The reference pages are generated from the docstrings in `src/`. Use the search bar
(++slash++ or ++s++) to jump to any class or function, and expand *Source code* to see
the implementation.

| Package | What's inside |
|---|---|
| [`src.data`](data.md) | EchoNext loader, `ECGRecord`, `DatasetManifest`, PyTorch dataset, patient-safe splits |
| [`src.preprocessing`](preprocessing.md) | Signal QC and filtering, document rectification, illumination/contrast, MobileNetV3 tensor transforms |
| [`src.rendering`](rendering.md) | ECG paper layout and renderer, phone-photo simulator |
| [`src.vision`](vision.md) | Waveform-to-image conversion, image dataset, MobileNetV3, training, `SHDPredictor` |
| [`src.utils`](utils.md) | Project paths and logging |

!!! tip "Most people only need these"
    - `src.data.EchoNextDataset` - read ECGs and labels
    - `src.rendering.ECGPaperRenderer` - draw an ECG
    - `src.vision.convert_echonext_to_images` - build training images
    - `src.vision.SHDPredictor` - score a photo

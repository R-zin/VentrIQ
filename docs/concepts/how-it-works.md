# How the model learns from images

This page explains the machine-learning idea behind VentriQ without assuming a
deep-learning background.

## The problem: there are no labelled ECG photos

To train an image model you need thousands of images *and* the right answer for each one.
Nobody has 100,000 phone photos of ECG printouts paired with echocardiogram results.

EchoNext has the next best thing: 100,000 **digital** ECGs with echo-confirmed labels. So
VentriQ **manufactures** the photos:

```mermaid
flowchart LR
    W["Digital ECG\n(numbers)"] -->|"draw on paper\n(Phase 4)"| P["Clean printout\nimage"]
    P -->|"fake a phone photo\n(Phase 5)"| Ph["Tilted, shadowed\nphoto"]
    Ph -->|"straighten & clean\n(shared step)"| C["Canonical image"]
    C --> M{{"MobileNetV3"}}
    L["Echo label\n(SHD yes/no)"] -.->|"teaches"| M
```

Because each image is drawn from a known ECG, its label is known too.

## The trick: one shared clean-up step

A model only works on new images that look like the images it was trained on. A user's
photo will be tilted, unevenly lit and full of background, while a freshly drawn printout is
perfect. VentriQ closes that gap with a single component, the
[`ECGImageCanonicalizer`](../reference/api/vision.md#src.vision.canonical.ECGImageCanonicalizer),
used in **both** places:

=== "When building the training set"

    1. Draw the ECG on paper.
    2. In about half the cases, simulate a phone photo of it.
    3. **Canonicalize**: find the paper, straighten it, resize it to 800 x 543 px,
       even out the lighting and boost contrast.
    4. Save the result to disk.

=== "When a user submits a photo"

    1. Load the user's photo or scan.
    2. **Canonicalize** with *exactly the same settings* (they're stored inside the model
       checkpoint, so they can't get out of sync).
    3. Feed it to the model.

!!! success "Why this matters"
    The model never sees "raw" photos - only canonical images - in both training and
    real use. That makes its job much easier and its predictions more trustworthy.

## Making the model robust: domain randomization

Real ECG printouts vary between hospitals and machines. To stop the model from latching
onto one look, every training image gets randomly chosen settings:

| What varies | Range | Why |
|---|---|---|
| Grid style | pink, red, gray, green, or no grid | Different ECG carts and printers |
| Trace thickness | 1.0 - 2.0 px | Printer and scan quality |
| Amplitude scale | 4.5 - 8.0 mm per SD | EchoNext isn't in millivolts (see the [primer](ecg-primer.md#try-it-ecg-paper-calculator)) |
| Phone-photo effect | none 50%, mild 30%, moderate 20% | How carefully people take photos |

During training, extra cheap variations are added on the fly: small rotations and shifts,
brightness/contrast/colour jitter, occasional grayscale and slight blur.

!!! tip "Random but repeatable"
    Every random choice is derived from `(seed, record_id, variant)`. Re-running the
    conversion produces byte-identical images, no matter how many CPU workers you use.

## Avoiding shortcuts and leaks

Models are lazy: they'll use any shortcut that predicts the label. VentriQ blocks the
obvious ones:

- **No identifiers on the paper.** The header only says "12-Lead ECG" - no record ID or patient ID
  that the model could memorize (and no PHI in the images).
- **Patient-level splits.** The official EchoNext train/val/test split is kept, so the same
  patient never appears in both training and testing.
- **Test set used once.** The model is chosen on the validation set; the test set is only
  scored at the very end.

## The model: MobileNetV3

[MobileNetV3](https://arxiv.org/abs/1905.02244) is a convolutional neural network designed
to run fast on phones. VentriQ uses the torchvision implementation, optionally starting from
ImageNet-pretrained weights, and replaces the final layer with a single output: the
log-odds that the ECG shows structural heart disease.

=== "small"
    ~1.5 M parameters. Fast; good for quick experiments and weak hardware.

=== "large"
    ~4.2 M parameters. More accurate; the default.

Inputs are 640 x 448 pixels by default. MobileNetV3 doesn't need square images, so the ECG's
wide shape is kept.

## How results are measured

| Metric | Plain-language meaning |
|---|---|
| AUROC | If you pick one sick and one healthy ECG at random, how often does the model score the sick one higher? 0.5 = guessing, 1.0 = perfect. |
| AUPRC | How well the model finds positives while keeping false alarms low. More informative when positives are rare. |
| Sensitivity | Of the truly sick, the share the model flags. |
| Specificity | Of the truly healthy, the share the model clears. |
| PPV / NPV | How often a positive / negative flag is correct. |

The decision threshold (probability above which we say "SHD") is chosen on the validation
set to balance sensitivity and specificity (the *Youden* point), then stored in the
checkpoint.

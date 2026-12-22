---
title: Home
hide:
  - navigation
---

<div class="vq-hero" markdown>

# :material-heart-pulse: VentriQ

<p class="vq-tagline">
VentriQ teaches a small neural network to spot <strong>structural heart disease</strong> from a
<strong>photo of a paper ECG</strong> - the kind of picture anyone can take with a phone.
It turns 100,000 digital ECGs from the EchoNext dataset into realistic ECG-paper images and photos,
trains a MobileNetV3 on them, and then scores new images supplied by a user.
</p>

[Get started in 5 minutes :material-rocket-launch:](getting-started.md){ .md-button .md-button--primary }
[See how it works :material-sitemap:](concepts/how-it-works.md){ .md-button }

</div>

!!! warning "Research software, not a medical device"
    VentriQ is a research pipeline. Its predictions have not been clinically validated and must
    never be used to diagnose or treat anyone.

## The idea in one picture

Click any box to jump to the page that explains that step.

```mermaid
flowchart LR
    A[("EchoNext\n100k digital ECGs\n+ echo labels")] --> B["1-3 Load, check &\ncatalogue the data"]
    B --> C["4 Draw each ECG\non clinical paper"]
    C --> D["5 Make it look like\na phone photo"]
    D --> E["6 Clean it up the same\nway a user photo is"]
    E --> F{{"MobileNetV3\nCNN"}}
    F --> G(["SHD probability"])
    U["User's ECG photo"] -.-> E

    click A "pipeline/phase-1-exploration/" "Phase 1: explore the dataset"
    click B "pipeline/" "Pipeline overview"
    click C "pipeline/phase-4-rendering/" "Phase 4: draw ECG paper"
    click D "pipeline/phase-5-vision/" "Phase 5: phone-photo simulation"
    click E "concepts/how-it-works/" "Why one shared clean-up step matters"
    click F "pipeline/phase-6-shd-classifier/" "Phase 6: images & MobileNetV3"
    click G "guides/predict-from-photo/" "Predict from a photo"
    click U "guides/predict-from-photo/" "Predict from a photo"
```

## Where do you want to start?

<div class="grid cards" markdown>

-   :material-rocket-launch:{ .lg .middle } **Run it now**

    ---

    Install, generate a small mock dataset and run the whole pipeline on your laptop.
    No real patient data needed.

    [:octicons-arrow-right-24: Getting started](getting-started.md)

-   :material-heart-flash:{ .lg .middle } **New to ECGs?**

    ---

    What the squiggles mean, what LVEF and SHD are, and an interactive
    ECG-paper calculator.

    [:octicons-arrow-right-24: ECG primer](concepts/ecg-primer.md)

-   :material-brain:{ .lg .middle } **Train a model**

    ---

    Convert EchoNext into images, then train and evaluate MobileNetV3 step by step.

    [:octicons-arrow-right-24: Training guide](guides/train-shd-model.md)

-   :material-cellphone-check:{ .lg .middle } **Score a photo**

    ---

    Give the trained model a phone photo or scan of a 12-lead ECG and get a probability back.

    [:octicons-arrow-right-24: Prediction guide](guides/predict-from-photo.md)

-   :material-console:{ .lg .middle } **Command reference**

    ---

    Every script and option, generated from the code itself.

    [:octicons-arrow-right-24: CLI reference](reference/cli.md)

-   :material-api:{ .lg .middle } **Python API**

    ---

    Searchable reference for every public class and function, with source code.

    [:octicons-arrow-right-24: API reference](reference/api/index.md)

</div>

## The six phases at a glance

| Phase | In plain words | Main output |
|---|---|---|
| [1. Explore](pipeline/phase-1-exploration.md) | Open the dataset, count patients, check nothing leaks between train and test | Exploration report & plots |
| [2. Quality](pipeline/phase-2-preprocessing.md) | Flag flat, clipped or noisy leads; optional filtering | Quality report |
| [3. Manifest](pipeline/phase-3-manifest.md) | One reproducible catalogue of every usable ECG and its labels | `dataset_manifest.json` |
| [4. Render](pipeline/phase-4-rendering.md) | Draw each ECG on standard pink grid paper | ECG paper images |
| [5. Photo](pipeline/phase-5-vision.md) | Fake a phone photo (tilt, shadows, glare), then straighten it back | Rectified images |
| [6. Learn](pipeline/phase-6-shd-classifier.md) | Build the image dataset, train MobileNetV3, predict SHD | `best.pt` model + predictions |

??? question "Why images instead of the raw signal?"
    Most ECGs in the world still live on paper or in PDF printouts, not as digital
    signals. A model that reads a *photo* of the printout can be used anywhere a phone
    camera is available. EchoNext gives us the digital signal *and* echocardiogram-confirmed
    labels, so we draw the paper ourselves and teach the model to read it.

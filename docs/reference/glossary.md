# Glossary

Terms used across VentriQ, in plain language. Abbreviations are also explained in a tooltip
when you hover over them anywhere on the site.

## Medical

12-lead ECG
:   A standard ECG recording that views the heart's electrical activity from 12 angles (I, II, III, aVR, aVL, aVF, V1-V6).

Echocardiogram (echo)
:   An ultrasound of the heart. It measures LVEF, valve function and wall thickness, and
    provides EchoNext's labels.

LVEF
:   Left Ventricular Ejection Fraction: the share of blood pumped out per beat. ≤ 45% =
    moderately-to-severely reduced; ≤ 35% = severely reduced.

SHD
:   Structural Heart Disease. In VentriQ, EchoNext's `shd_moderate_or_greater_flag`: at
    least one moderate-or-worse structural abnormality.

Rhythm strip
:   A continuous 10-second trace of one lead (lead II in VentriQ) along the bottom of the page.

Calibration pulse
:   The 1 mV x 0.2 s rectangle at the start of each row, showing the paper's scale.

## Data

EchoNext
:   A public dataset (PhysioNet / Columbia University Irving Medical Center) of ~100k 12-lead
    ECGs paired with echocardiography findings.

Split
:   A partition of the data: `train` (learning), `val` (choosing settings and the threshold), `test`
    (final, one-time evaluation).

Patient leakage
:   The same patient appearing in two splits. It inflates results and VentriQ checks for it.

Manifest
:   A file listing every record (or image) with its labels and provenance:
    `reports/dataset_manifest.json` (Phase 3) and `data/images/shd/image_manifest.csv` (Phase 6).

Z-score
:   A value expressed as standard deviations from the mean. EchoNext amplitudes are z-scores,
    not millivolts.

## Images & machine learning

Rendering
:   Drawing a digital ECG onto an image of ECG paper.

Rectification
:   Undoing camera perspective: finding the paper's corners and warping them back to a flat rectangle.

Canonical view
:   The standard cleaned-up image (rectified, 800x543, lighting-normalized, contrast-enhanced)
    used for both training and prediction.

Domain randomization
:   Randomly varying appearance (grid colour, line width, scale, photo effects) during
    training, so the model ignores them.

Augmentation
:   Small random changes applied to training images on the fly (shifts, brightness, blur).

MobileNetV3
:   A compact convolutional neural network designed for phones, available in *small* and *large* sizes.

Pretrained weights
:   Starting the network from weights already trained on ImageNet photos, which speeds up learning.

Logit / probability
:   The model outputs a logit; the sigmoid function turns it into a probability between 0 and 1.

Threshold
:   The probability above which an ECG is called positive. VentriQ picks it on the validation
    set using the Youden index (maximizing sensitivity + specificity).

Checkpoint (`best.pt`)
:   Saved model weights plus everything needed to reproduce preprocessing: architecture,
    input size, canonicalization settings and threshold.

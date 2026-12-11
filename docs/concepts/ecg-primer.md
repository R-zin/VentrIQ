# ECG & heart-disease primer

Everything you need to know about the medicine to follow the rest of these docs - no
clinical background required. Hover over underlined abbreviations anywhere on this site
to see what they mean.

## What is an ECG?

Every heartbeat starts with an electrical wave. An ECG records that wave using electrodes
on the skin. A **12-lead ECG** looks at the same heartbeat from 12 different angles
("leads"), named:

| Group | Leads | Looks at the heart from... |
|---|---|---|
| Limb leads | I, II, III | the arms and legs (frontal plane) |
| Augmented limb leads | aVR, aVL, aVF | in-between angles of the frontal plane |
| Chest leads | V1 - V6 | across the chest, front to left side |

Each beat has a recognisable shape:

```mermaid
flowchart LR
    P["P wave\natria contract"] --> QRS["QRS complex\nventricles contract\n(the big spike)"] --> T["T wave\nventricles recover"]
```

## Reading ECG paper

Printed ECGs use a standard grid so that distances mean the same thing everywhere:

- **Horizontal = time.** Paper moves at 25 mm per second, so 1 small box (1 mm) = 0.04 s and
  1 big box (5 mm) = 0.2 s.
- **Vertical = voltage.** 10 mm = 1 mV, so 1 small box = 0.1 mV.
- **Calibration pulse.** The little rectangle at the start of each row is a 1 mV x 0.2 s
  reference, so you can check the scale.

The standard printout VentriQ draws is the **3x4 + rhythm strip** layout: three rows of four
leads (2.5 s each) plus a full 10-second strip of lead II at the bottom.

### Try it: ECG paper calculator

Change the numbers to see how distances on the paper translate into time, voltage and
heart rate. The preview draws a synthetic heartbeat with the same conventions VentriQ uses.

<div class="vq-calc" markdown="0">
  <div class="vq-calc-row">
    <div>
      <label for="vq-speed">Paper speed</label>
      <select id="vq-speed" data-vq="speed">
        <option value="25" selected>25 mm/s (standard)</option>
        <option value="50">50 mm/s</option>
      </select>
    </div>
    <div>
      <label for="vq-gain">Voltage gain</label>
      <select id="vq-gain" data-vq="gain">
        <option value="5">5 mm/mV</option>
        <option value="10" selected>10 mm/mV (standard)</option>
        <option value="20">20 mm/mV</option>
      </select>
    </div>
    <div>
      <label for="vq-scale">EchoNext amplitude scale: <span data-vq="scale-label">6.0</span> mm per SD</label>
      <input id="vq-scale" data-vq="scale" type="range" min="3" max="10" step="0.5" value="6" style="width:100%">
    </div>
  </div>
  <div class="vq-calc-row" style="margin-top:0.9rem">
    <div>
      <label for="vq-hmm">Horizontal distance (mm)</label>
      <input id="vq-hmm" data-vq="hmm" type="number" min="0" step="1" value="5">
      <output data-vq="seconds"></output>
    </div>
    <div>
      <label for="vq-vmm">Vertical height (mm)</label>
      <input id="vq-vmm" data-vq="vmm" type="number" min="0" step="1" value="10">
      <output data-vq="millivolts"></output>
      <output data-vq="zscore" style="font-size:0.8rem;font-weight:500"></output>
    </div>
    <div>
      <label for="vq-rr">Distance between two R spikes (mm)</label>
      <input id="vq-rr" data-vq="rrmm" type="number" min="5" step="1" value="20">
      <output data-vq="hr"></output>
    </div>
  </div>
  <canvas aria-label="Synthetic ECG preview on millimetre paper"></canvas>
  <p class="vq-note">
    Preview: 1 mm of paper = 4 screen pixels. The heart rate from the R-to-R distance drives the preview.
    EchoNext stores amplitudes as standard deviations (SD), not millivolts - see the "SD" value under the
    vertical height and the slider above.
  </p>
</div>

!!! info "Why the amplitude slider exists"
    EchoNext waveforms are **z-score standardized**: each value is "how many standard
    deviations from the mean", not millivolts. When VentriQ draws them on paper it has to
    pick a scale (default 6 mm per SD). Because the right scale is unknown, the image
    converter picks a **random scale between 4.5 and 8 mm/SD** for every image, so the model
    learns to cope with printouts that look taller or shorter.

## What VentriQ tries to predict

The EchoNext dataset links each ECG to an **echocardiogram** (an ultrasound of the heart)
taken around the same time. The echo provides the "ground truth" labels:

LVEF (Left Ventricular Ejection Fraction)
:   The percentage of blood the left ventricle pushes out with each beat. Normal is about
    50-70%. **≤ 45%** means moderate-to-severe weakness (`lvef_lte_45_flag`); **≤ 35%** is severe.

SHD (Structural Heart Disease)
:   EchoNext's composite flag `shd_moderate_or_greater_flag`: the patient has at least one
    moderate-or-worse structural problem, such as reduced LVEF, thickened heart walls,
    significant valve disease, right-ventricle dysfunction, pericardial effusion or raised
    pulmonary pressure. **This is the default target VentriQ's image model learns.**

!!! question "Can a doctor see SHD on an ECG?"
    Usually not reliably by eye. Structural problems leave subtle fingerprints in the
    ECG that deep-learning models can pick up from large datasets. That's exactly why a
    100,000-ECG dataset with echo-confirmed labels is valuable.

## Key facts about EchoNext

| Property | Value |
|---|---|
| ECGs | ~100,000, 12 leads each |
| Sampling | 250 Hz for 10 s = 2,500 samples per lead |
| Array shape on disk | `(N, 1, 2500, 12)` per split, memory-mapped |
| Pre-processing already applied | median filtering, 0.1/99.9 percentile clipping, z-score standardization |
| Splits | official `train`, `val`, `test` (and `no_split`) - **no patient appears in two splits** |
| Labels | `lvef_value`, `lvef_lte_45_flag`, `shd_moderate_or_greater_flag`, and per-condition flags |

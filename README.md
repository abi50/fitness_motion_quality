# Fitness Motion Quality

A Python ML pipeline for assessing fitness exercise quality using 3D skeletal
motion capture data from the REHAB24-6 dataset. The goal is binary
classification of exercise repetitions as correct (1) or incorrect (0). An
LSTM classifier for Exercise 6 is implemented and trained.

## Setup

Requires Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### Data

This repo does not include the raw dataset (too large for GitHub). You'll
need:

- `data/raw/3d_joints.zip`
- `data/raw/Segmentation.csv` (included)

from the REHAB24-6 dataset, placed under `data/raw/`.

## Usage

Run the pipeline stages in order:

```bash
python data/raw/process_rehab24_6.py     # zip + Segmentation.csv -> data/interim/organized_data_30fps_with_person.npz
python src/data/normalize.py             # -> data/processed/normalized_data_with_person.npz
python src/data/prepare_ex6_dataset.py   # filter Ex6, add velocity, pad -> data/processed/ex6_ready_dataset.npz
python src/models/train_lstm_ex6.py      # LOSO CV + final deployment model -> models/ex6_lstm_best.keras
```

`process_rehab24_6.py` reads directly from `data/raw/3d_joints.zip` and
`data/raw/Segmentation.csv` — there is no separate raw-extraction/organize
step. It assigns `person_id` per sequence up front, which is why every
downstream file is `..._with_person`.

A pretrained model is included at `models/ex6_lstm_best.keras`, so the
training step can be skipped if you just want to run inference.

## Architecture

### Data flow

```
data/raw/3d_joints.zip + Segmentation.csv
    -> data/interim/organized_data_30fps_with_person.npz  (raw extraction w/ person_id, ~102 MB)
    -> data/processed/normalized_data_with_person.npz     (normalized, ~34 MB)
    -> data/processed/ex6_ready_dataset.npz                (Ex6 only, padded, pos+velocity, ~10 MB)
    -> models/ex6_lstm_best.keras                          (trained LSTM)
```

### Array shape convention

- Raw: `(T, J, D)` — T frames, J=26 joints, D=4 (x, y, z, confidence)
- Normalized: `(T, J, 3)` — confidence dropped; xyz centered on Hips (joint 0),
  rotated to a canonical facing direction, scaled by mean distance-from-root

Sequences are **variable length** (no padding) through the normalized stage —
stored as object arrays in `.npz`. Padding only happens in
`prepare_ex6_dataset.py`, per-exercise, using the 95th-percentile length as
`max_len`.

### Normalization logic (`src/data/normalize.py`)

1. Drop confidence channel, keep xyz only
2. Subtract root joint (joint 0 = Hips) to center skeleton
3. Rotate the horizontal (X-Z) plane so every sequence faces the same
   canonical direction, based on the average left/right hip vector (removes
   arbitrary room-orientation variance)
4. Divide by mean distance-from-root across all frames and joints (body-size
   invariance)

### Metadata per segment

Each segment stores: `video_id`, `exercise_id` (1–6), `person_id`, `label`
(0/1 correctness), `direction` (cam17 orientation), `lighting`, plus a `meta`
dict (joint names, fps, dataset name).

### Ex6-specific preparation (`src/data/prepare_ex6_dataset.py`)

- Filters to `exercise_id == 6`
- Computes frame-to-frame velocity per joint and concatenates with position:
  `(T, J, 3)` -> `(T, J, 6)`
- Pads/truncates to the 95th-percentile sequence length using a large
  sentinel value (`MASK_VALUE = -100.0`, safe since normalized values are in
  roughly `[-2, 2]`) so a Keras `Masking` layer can distinguish padding from
  real frames
- Flattens to `(N, T, J*6)` for model input; also stores per-sequence
  `lengths` (pre-padding) for use as an auxiliary duration feature

### Model (`src/models/train_lstm_ex6.py`)

- Small model: `Masking -> LSTM(32, dropout=0.3, L2) -> concat with a
  duration feature -> Dense -> Dense(1, sigmoid)`. Kept small deliberately —
  Ex6 has only 9 subjects total, so an over-parameterized model memorizes
  rather than generalizes.
- Training-set-only augmentation: left/right mirror, small rotation jitter,
  Gaussian noise (each is a transform that shouldn't change rep correctness)
- Evaluated with **Leave-One-Subject-Out (LOSO)** cross-validation (9 folds)
  rather than a single fixed train/val/test split — with only 9 subjects, a
  fixed split makes reported accuracy hinge on which subjects land in test
- After LOSO reporting, a final deployment model is fit on (almost) all
  data — 2 subjects held out only to pick an early-stopping point — and saved
  to `models/ex6_lstm_best.keras`

### Dataset stats

- ~4,000+ segmented repetitions across 6 exercises
- Binary labels, slightly imbalanced (more correct than incorrect)
- Exercise 6: 195 samples (134 correct, 61 incorrect), 9 unique subjects

## Joint skeleton

26 joints defined in `src/data/joints_names.txt`. Standard hierarchy:
Hips -> Spine -> Neck/Head, bilateral arms and legs.

## Notes

- Code comments may appear in Hebrew
- No formal test suite or linting config exists

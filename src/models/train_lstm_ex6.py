import functools
import json
import time
from datetime import datetime, timezone
import numpy as np
from pathlib import Path

# stdout is fully buffered when redirected to a file/pipe (e.g. a background
# run), so without flush=True nothing shows up until the whole script exits.
print = functools.partial(print, flush=True)

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut, GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Masking, LSTM, Dense, Dropout, Concatenate
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

tf.get_logger().setLevel("ERROR")  # silence retracing/GPU-availability noise, not errors we act on

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "ex6_ready_dataset.npz"
MODEL_PATH = PROJECT_ROOT / "models" / "ex6_lstm_best.keras"
RESULTS_PATH = PROJECT_ROOT / "results" / "ex6_loso_results.json"

NUM_JOINTS = 26
CHANNELS_PER_JOINT = 6  # xyz position | xyz velocity, see prepare_ex6_dataset.py
SEED = 42

# Kept small deliberately for CPU wall-clock time: 9 LOSO folds + 1 final
# fit means ~10 full trainings per run, so per-fold cost multiplies fast.
EPOCHS = 50
BATCH_SIZE = 32
N_AUGMENT = 2

# Left/right joint index pairs, for mirror augmentation (src/data/joints_names.txt)
MIRROR_PAIRS = [
    (6, 11), (7, 12), (8, 13), (9, 14), (10, 15),      # shoulder/arm/hand
    (16, 21), (17, 22), (18, 23), (19, 24), (20, 25),  # hip/leg/foot
]


# --- augmentation -----------------------------------------------------
# Ex6 has only 9 subjects total, so the raw dataset is far too small for
# an LSTM on its own. These transforms are all things that shouldn't
# change whether a rep is "correct": which side of the body is used,
# small residual facing-angle error left over from normalize.py, and
# joint-position noise. Padded timesteps (all channels == mask_value)
# are left untouched so they still get masked correctly downstream.

def _real_frame_mask(seq, mask_value):
    return ~np.all(seq == mask_value, axis=(1, 2))


def mirror_sequence(seq_flat, mask_value):
    T = seq_flat.shape[0]
    seq = seq_flat.reshape(T, NUM_JOINTS, CHANNELS_PER_JOINT).copy()
    real = _real_frame_mask(seq, mask_value)

    real_seq = seq[real]
    real_seq[:, :, 0] *= -1  # flip X (position)
    real_seq[:, :, 3] *= -1  # flip X (velocity)
    for left, right in MIRROR_PAIRS:
        real_seq[:, [left, right], :] = real_seq[:, [right, left], :]
    seq[real] = real_seq

    return seq.reshape(T, NUM_JOINTS * CHANNELS_PER_JOINT)


def jitter_rotate(seq_flat, mask_value, rng, max_deg=15.0):
    theta = np.deg2rad(rng.uniform(-max_deg, max_deg))
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    T = seq_flat.shape[0]
    seq = seq_flat.reshape(T, NUM_JOINTS, CHANNELS_PER_JOINT).copy()
    real = _real_frame_mask(seq, mask_value)

    for x_ch in (0, 3):  # x channels for position, then velocity
        z_ch = x_ch + 2
        x = seq[real, :, x_ch]
        z = seq[real, :, z_ch]
        seq[real, :, x_ch] = x * cos_t + z * sin_t
        seq[real, :, z_ch] = -x * sin_t + z * cos_t

    return seq.reshape(T, NUM_JOINTS * CHANNELS_PER_JOINT)


def add_noise(seq_flat, mask_value, rng, std=0.02):
    T = seq_flat.shape[0]
    seq = seq_flat.reshape(T, NUM_JOINTS, CHANNELS_PER_JOINT).copy()
    real = _real_frame_mask(seq, mask_value)
    seq[real] += rng.normal(0, std, size=seq[real].shape).astype(np.float32)
    return seq.reshape(T, NUM_JOINTS * CHANNELS_PER_JOINT)


def augment_training_set(X, y, durations, mask_value, n_augment=N_AUGMENT, seed=SEED):
    rng = np.random.default_rng(seed)
    X_all, y_all, dur_all = [X], [y], [durations]

    for _ in range(n_augment):
        copies = []
        for seq in X:
            s = mirror_sequence(seq, mask_value) if rng.random() < 0.5 else seq
            s = jitter_rotate(s, mask_value, rng)
            s = add_noise(s, mask_value, rng)
            copies.append(s)
        X_all.append(np.stack(copies))
        y_all.append(y)
        dur_all.append(durations)

    return np.concatenate(X_all), np.concatenate(y_all), np.concatenate(dur_all)


# --- model --------------------------------------------------------------
# Deliberately small: the old model (LSTM(64)->LSTM(32)->Dense(32), tens of
# thousands of params) was trained on ~110 sequences and had every incentive
# to memorize rather than generalize. One small LSTM + heavy dropout/L2 is
# still probably over capacity for 9 subjects, but far less so.
#
# recurrent_dropout is intentionally NOT used: any nonzero recurrent_dropout
# forces Keras off its fused LSTM implementation and onto a much slower
# unrolled fallback (this is what made the first CPU run take 10+ min/fold).
# Regular (input) dropout doesn't have that penalty, so regularization here
# leans on that plus L2 plus augmentation instead.

def build_model(max_len, feat_dim, mask_value):
    seq_input = Input(shape=(max_len, feat_dim), name="sequence")
    dur_input = Input(shape=(1,), name="duration")

    x = Masking(mask_value=mask_value)(seq_input)
    x = LSTM(32, dropout=0.3, kernel_regularizer=l2(1e-3))(x)

    d = Dense(8, activation="relu")(dur_input)

    merged = Concatenate()([x, d])
    merged = Dense(16, activation="relu", kernel_regularizer=l2(1e-3))(merged)
    merged = Dropout(0.3)(merged)
    out = Dense(1, activation="sigmoid")(merged)

    model = Model(inputs=[seq_input, dur_input], outputs=out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def make_callbacks():
    return [
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
    ]


def main():
    # Weight init and dropout masks are otherwise nondeterministic, so two
    # runs of the same fold produce different results - makes it impossible
    # to tell a real improvement from noise. Augmentation has its own
    # explicit per-fold seed (SEED + fold_i) already and is unaffected.
    tf.keras.utils.set_random_seed(SEED)

    data = np.load(DATA_PATH, allow_pickle=True)

    X = data["sequences"]           # (N, T, J*6)
    y = data["labels"].astype(np.float32)
    person_ids = data["person_ids"]
    lengths = data["lengths"].astype(np.float32)
    max_len = int(data["max_len"])
    mask_value = float(data["mask_value"])

    print("X:", X.shape, "y:", y.shape)
    print("Unique persons:", len(np.unique(person_ids)))
    print("Label distribution:", dict(zip(*np.unique(y, return_counts=True))))

    norm_lengths = (lengths / max_len).astype(np.float32)

    # A single fixed 5/2/2-subject split (the old approach) makes the
    # reported accuracy hinge entirely on which 2 people ended up in test -
    # with a balanced 20/20 test set, "always predict Correct" already
    # scores 50%, which is indistinguishable from what was reported.
    # Leave-One-Subject-Out uses every subject as the test set exactly
    # once, giving a much more trustworthy estimate from this little data.
    logo = LeaveOneGroupOut()
    n_folds = logo.get_n_splits(groups=person_ids)

    fold_accs, fold_f1s, fold_persons, fold_baselines = [], [], [], []
    all_y_true, all_y_pred = [], []

    for fold_i, (trainval_idx, test_idx) in enumerate(logo.split(X, y, groups=person_ids)):
        fold_start = time.time()
        print(f"\nFold {fold_i + 1}/{n_folds} starting...")
        rng = np.random.default_rng(SEED + fold_i)
        trainval_persons = np.unique(person_ids[trainval_idx])
        # A single validation person is a very noisy early-stopping signal -
        # with only ~8 trainval subjects, one unlucky (near one-class) person
        # can pin val_accuracy at a near-constant value for the whole run.
        # Using ~1/4 of the trainval subjects shrinks that noise.
        n_val_persons = max(1, round(0.25 * len(trainval_persons)))
        val_persons = rng.choice(trainval_persons, size=n_val_persons, replace=False)

        train_idx = trainval_idx[~np.isin(person_ids[trainval_idx], val_persons)]
        val_idx = trainval_idx[np.isin(person_ids[trainval_idx], val_persons)]

        X_train, y_train, dur_train = augment_training_set(
            X[train_idx], y[train_idx], norm_lengths[train_idx], mask_value
        )

        classes = np.unique(y_train)
        class_weights = dict(zip(classes, compute_class_weight(
            class_weight="balanced", classes=classes, y=y_train
        )))

        model = build_model(max_len, X.shape[2], mask_value)
        model.fit(
            {"sequence": X_train, "duration": dur_train}, y_train,
            validation_data=(
                {"sequence": X[val_idx], "duration": norm_lengths[val_idx]},
                y[val_idx],
            ),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            class_weight=class_weights,
            callbacks=make_callbacks(),
            verbose=2,
        )

        probs = model.predict(
            {"sequence": X[test_idx], "duration": norm_lengths[test_idx]}, verbose=0
        ).reshape(-1)
        preds = (probs >= 0.5).astype(int)
        y_test = y[test_idx]

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, zero_division=0)
        # Always-predict-majority-class baseline for this held-out person.
        # Without this, a fold's accuracy alone can't be told apart from
        # the model just defaulting to that person's dominant label.
        baseline = max(np.mean(y_test == 1), np.mean(y_test == 0))
        fold_accs.append(acc)
        fold_f1s.append(f1)
        fold_baselines.append(baseline)
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(preds.tolist())

        held_out = np.unique(person_ids[test_idx])[0]
        fold_persons.append(str(held_out))
        elapsed = time.time() - fold_start
        print(f"Fold {fold_i + 1}/{n_folds} done (held-out person {held_out}, "
              f"n={len(test_idx)}): acc={acc:.3f} f1={f1:.3f} "
              f"majority_baseline={baseline:.3f} (delta={acc - baseline:+.3f}) [{elapsed:.0f}s]")

    print("\n=== Leave-One-Subject-Out results (Ex6) ===")
    print(f"Mean accuracy:          {np.mean(fold_accs):.3f} +/- {np.std(fold_accs):.3f}")
    print(f"Mean F1:                {np.mean(fold_f1s):.3f} +/- {np.std(fold_f1s):.3f}")
    print(f"Mean majority baseline: {np.mean(fold_baselines):.3f}")
    print(f"Mean delta over baseline: {np.mean(fold_accs) - np.mean(fold_baselines):+.3f}")

    print("\nPooled confusion matrix:")
    print(confusion_matrix(all_y_true, all_y_pred))

    print("\nPooled classification report:")
    report = classification_report(
        all_y_true, all_y_pred, target_names=["Incorrect", "Correct"], output_dict=True
    )
    print(classification_report(all_y_true, all_y_pred, target_names=["Incorrect", "Correct"]))

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_folds": n_folds,
        "mean_accuracy": float(np.mean(fold_accs)),
        "std_accuracy": float(np.std(fold_accs)),
        "mean_f1": float(np.mean(fold_f1s)),
        "std_f1": float(np.std(fold_f1s)),
        "mean_majority_baseline": float(np.mean(fold_baselines)),
        "mean_delta_over_baseline": float(np.mean(fold_accs) - np.mean(fold_baselines)),
        "per_fold": [
            {"held_out_person": p, "accuracy": a, "f1": f, "majority_baseline": b, "delta": a - b}
            for p, a, f, b in zip(fold_persons, fold_accs, fold_f1s, fold_baselines)
        ],
        "confusion_matrix": confusion_matrix(all_y_true, all_y_pred).tolist(),
        "classification_report": report,
    }, indent=2))
    print("Saved LOSO results to:", RESULTS_PATH)

    # Final deployment model: fit on (almost) everyone, holding out 2
    # subjects only to pick a stopping point. LOSO above is what tells you
    # whether this approach actually works - this just produces an artifact.
    print("\nTraining final deployment model on all data...")
    gss = GroupShuffleSplit(n_splits=1, test_size=2, random_state=SEED)
    fit_idx, holdout_idx = next(gss.split(X, y, groups=person_ids))

    X_fit, y_fit, dur_fit = augment_training_set(
        X[fit_idx], y[fit_idx], norm_lengths[fit_idx], mask_value
    )
    classes = np.unique(y_fit)
    class_weights = dict(zip(classes, compute_class_weight(
        class_weight="balanced", classes=classes, y=y_fit
    )))

    final_model = build_model(max_len, X.shape[2], mask_value)
    final_model.fit(
        {"sequence": X_fit, "duration": dur_fit}, y_fit,
        validation_data=(
            {"sequence": X[holdout_idx], "duration": norm_lengths[holdout_idx]},
            y[holdout_idx],
        ),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=make_callbacks(),
        verbose=2,
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_model.save(MODEL_PATH)
    print("Saved deployment model to:", MODEL_PATH)


if __name__ == "__main__":
    main()

import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IN_PATH = PROJECT_ROOT / "data" / "processed" / "normalized_data_with_person.npz"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "ex6_ready_dataset.npz"

EXERCISE_ID = 6

# Normalized position/velocity values live in roughly [-2, 2], so this is
# far outside the real data range and safe to use as a Keras Masking
# sentinel without colliding with real (near-zero) frames.
MASK_VALUE = -100.0


def compute_velocity(seq):
    """
    seq: (T, J, 3) normalized positions
    returns: (T, J, 3) frame-to-frame displacement, first frame = 0.

    Raw position alone forces the model to infer motion from a stack of
    static poses; explicitly handing it velocity makes "how the joints are
    moving" (the actual signal for movement quality) directly available.
    """
    vel = np.zeros_like(seq)
    vel[1:] = seq[1:] - seq[:-1]
    return vel


def pad_sequence(seq, max_len, pad_value):
    """
    seq: (T, J, D)
    return: (max_len, J, D)

    Longer sequences are truncated; shorter ones are padded with
    pad_value (not 0.0 - see MASK_VALUE) so the Masking layer can tell
    padded steps apart from genuine data.
    """
    T, J, D = seq.shape

    if T > max_len:
        seq = seq[:max_len]
        T = max_len

    padded = np.full((max_len, J, D), pad_value, dtype=np.float32)
    padded[:T] = seq

    return padded


def main():
    data = np.load(IN_PATH, allow_pickle=True)

    sequences = data["sequences"]
    labels = data["labels"]
    exercise_ids = data["exercise_ids"]
    person_ids = data["person_ids"]
    video_ids = data["video_ids"]

    print("Loaded total samples:", len(sequences))

    # סינון Ex6 בלבד
    mask = exercise_ids == EXERCISE_ID

    ex6_sequences = sequences[mask]
    ex6_labels = labels[mask]
    ex6_person_ids = person_ids[mask]
    ex6_video_ids = video_ids[mask]

    print("\nAfter filtering Ex6:")
    print("Samples:", len(ex6_sequences))
    print("Correct:", np.sum(ex6_labels == 1))
    print("Incorrect:", np.sum(ex6_labels == 0))
    print("Unique persons:", len(np.unique(ex6_person_ids)))

    # בדיקת אורכי רצפים
    lengths = np.array([seq.shape[0] for seq in ex6_sequences], dtype=np.int32)

    print("\nSequence lengths:")
    print("Min:", lengths.min())
    print("Max:", lengths.max())
    print("Mean:", lengths.mean())
    print("Median:", np.median(lengths))

    # בוחרים max_len לפי אחוזון 95
    max_len = int(np.percentile(lengths, 95))
    print("Chosen max_len (95th percentile):", max_len)

    padded_sequences = []
    effective_lengths = []

    for seq in ex6_sequences:
        effective_len = min(seq.shape[0], max_len)

        velocity = compute_velocity(seq)
        combined = np.concatenate([seq, velocity], axis=-1)  # (T, J, 6)

        padded = pad_sequence(combined, max_len, MASK_VALUE)

        padded_sequences.append(padded)
        effective_lengths.append(effective_len)

    padded_sequences = np.array(padded_sequences, dtype=np.float32)
    effective_lengths = np.array(effective_lengths, dtype=np.int32)

    print("\nPadded dataset shape:", padded_sequences.shape)

    # flatten: (N, T, J, 6) -> (N, T, J*6)  [xyz position | xyz velocity]
    N, T, J, D = padded_sequences.shape
    flattened_sequences = padded_sequences.reshape(N, T, J * D)

    print("Flattened dataset shape:", flattened_sequences.shape)

    np.savez_compressed(
        OUT_PATH,
        sequences=flattened_sequences,
        labels=ex6_labels,
        person_ids=ex6_person_ids,
        video_ids=ex6_video_ids,
        lengths=effective_lengths,
        max_len=max_len,
        mask_value=MASK_VALUE,
        num_joints=26,
        channels_per_joint=D,
    )

    print("\nSaved Ex6 ready dataset to:", OUT_PATH)
    print("Done.")


if __name__ == "__main__":
    main()

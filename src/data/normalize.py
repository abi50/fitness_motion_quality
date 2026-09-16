import numpy as np
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]

IN_PATH = PROJECT_ROOT / "data" / "interim" / "organized_data_30fps_with_person.npz"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "normalized_data_with_person.npz"

ROOT_JOINT = 0        # Hips
LEFT_HIP_JOINT = 16   # LeftUpLeg
RIGHT_HIP_JOINT = 21  # RightUpLeg
# Y is the vertical axis in this mocap data (verified against raw joint
# coordinates: Head ~1.8, Foot ~0.03-0.1) -> X-Z is the horizontal plane.


def compute_facing_angle(centered_xyz):
    """
    centered_xyz: (T, J, 3), already centered on the root joint.

    People aren't all standing facing the same way in the capture volume,
    so the raw left/right hip vector points in an arbitrary direction in
    the X-Z plane per recording. Average it over the sequence (frames with
    a larger hip separation dominate, which naturally down-weights noisy
    near-together frames) to get one stable facing angle per sequence.
    """
    left = centered_xyz[:, LEFT_HIP_JOINT, [0, 2]]   # (T, 2) -> (x, z)
    right = centered_xyz[:, RIGHT_HIP_JOINT, [0, 2]]
    mean_vec = (left - right).mean(axis=0)
    return np.arctan2(mean_vec[1], mean_vec[0])


def rotate_horizontal(xyz, theta):
    """
    Rotate the X-Z (horizontal) plane so the hip axis points along +X;
    the vertical Y axis is untouched. theta is the angle returned by
    compute_facing_angle.
    """
    x = xyz[:, :, 0]
    z = xyz[:, :, 2]
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    out = xyz.copy()
    out[:, :, 0] = x * cos_t + z * sin_t
    out[:, :, 2] = -x * sin_t + z * cos_t
    return out


def normalize_sequence(seq):
    """
    seq: (T, J, 4) or (T, J, 3)
    returns: (T, J, 3)

    steps:
    1. Take XYZ only
    2. Center on root joint (Hips)
    3. Rotate around the vertical axis so every sequence faces the same
       canonical direction (removes arbitrary room-orientation variance
       that has nothing to do with movement quality)
    4. Scale by average body size
    """
    xyz = seq[:,:,:3].astype(np.float32)

    root = xyz[:, ROOT_JOINT:ROOT_JOINT+1, :] #(T,1,3)
    centered = xyz-root

    theta = compute_facing_angle(centered)
    oriented = rotate_horizontal(centered, theta)

    distances = np.linalg.norm(oriented, axis=2) #(T,J)
    scale = np.mean(distances)

    if scale > 0:
        oriented = oriented / scale

    return oriented.astype(np.float32)


def main():
    data = np.load(IN_PATH, allow_pickle=True)

    sequences = data["sequences"]
    labels = data["labels"]
    exercise_ids = data["exercise_ids"]
    person_ids = data["person_ids"]
    video_ids = data["video_ids"]

    directions = data["directions"] if "directions" in data.files else None
    lighting = data["lighting"] if "lighting" in data.files else None
    meta = data["meta"] if "meta" in data.files else None

    print("Loaded samples:", len(sequences))
    print("Loaded labels:", len(labels))
    print("Loaded exercise_ids:", len(exercise_ids))
    print("Loaded person_ids:", len(person_ids))
    print("Loaded video_ids:", len(video_ids))

    normalized_sequences = []

    for i, seq in enumerate(sequences):
        norm_seq = normalize_sequence(seq)
        normalized_sequences.append(norm_seq)

        if i == 0:
            print("Example raw shape:", seq.shape)
            print("Example normalized shape:", norm_seq.shape)

    normalized_sequences = np.array(normalized_sequences, dtype=object)

    save_dict = {
        "sequences": normalized_sequences,
        "labels": labels,
        "exercise_ids": exercise_ids,
        "person_ids": person_ids,
        "video_ids": video_ids,
    }

    if directions is not None:
        save_dict["directions"] = directions

    if lighting is not None:
        save_dict["lighting"] = lighting

    if meta is not None:
        save_dict["meta"] = meta

    np.savez_compressed(OUT_PATH, **save_dict)

    print("\nSaved normalized data to:", OUT_PATH)
    print("Number of normalized sequences:", len(normalized_sequences))
    print("Done.")


if __name__ == "__main__":
    main()
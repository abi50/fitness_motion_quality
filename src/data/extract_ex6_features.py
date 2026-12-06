import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IN_PATH = PROJECT_ROOT / "data" / "processed" / "ex6_ready_dataset.npz"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "ex6_features.npz"

NUM_JOINTS = 26
CHANNELS_PER_JOINT = 6  # xyz position | xyz velocity
FPS = 30.0

# Body-region grouping (src/data/joints_names.txt), used instead of raw
# per-joint features so the feature count stays small relative to the
# ~170 training samples per LOSO fold (9 subjects total).
JOINT_GROUPS = {
    "trunk": [0, 1, 2, 3, 4, 5],       # Hips, Spine, Spine1, Neck, Head, Head_end
    "left_arm": [6, 7, 8, 9, 10],
    "right_arm": [11, 12, 13, 14, 15],
    "left_leg": [16, 17, 18, 19, 20],
    "right_leg": [21, 22, 23, 24, 25],
}

FEATURE_NAMES = []
for group in JOINT_GROUPS:
    FEATURE_NAMES += [f"{group}_rom", f"{group}_peak_speed", f"{group}_jerk"]
FEATURE_NAMES += [
    "arm_rom_asymmetry", "arm_peak_speed_asymmetry",
    "leg_rom_asymmetry", "leg_peak_speed_asymmetry",
    "duration_seconds",
]


def group_stats(position, velocity, joint_idx):
    """position/velocity: (T, J, 3) for the real (unpadded) frames of one rep."""
    pos = position[:, joint_idx, :]                       # (T, n_joints, 3)
    rom = (pos.max(axis=0) - pos.min(axis=0))              # (n_joints, 3)
    rom_mag = np.linalg.norm(rom, axis=-1).mean()          # scalar

    speed = np.linalg.norm(velocity[:, joint_idx, :], axis=-1)  # (T, n_joints)
    peak_speed = speed.max(axis=0).mean()
    jerk = np.abs(np.diff(speed, axis=0)).mean() if speed.shape[0] > 1 else 0.0

    return rom_mag, peak_speed, jerk


def extract_features(seq_flat, length):
    """seq_flat: (T_padded, J*6) for one rep. Returns a (20,) feature vector."""
    real = seq_flat[:length].reshape(length, NUM_JOINTS, CHANNELS_PER_JOINT)
    position, velocity = real[..., :3], real[..., 3:]

    group_values = {}
    for group, idx in JOINT_GROUPS.items():
        group_values[group] = group_stats(position, velocity, idx)

    feats = []
    for group in JOINT_GROUPS:
        feats.extend(group_values[group])

    arm_rom_asym = abs(group_values["left_arm"][0] - group_values["right_arm"][0])
    arm_speed_asym = abs(group_values["left_arm"][1] - group_values["right_arm"][1])
    leg_rom_asym = abs(group_values["left_leg"][0] - group_values["right_leg"][0])
    leg_speed_asym = abs(group_values["left_leg"][1] - group_values["right_leg"][1])
    duration_seconds = length / FPS

    feats.extend([arm_rom_asym, arm_speed_asym, leg_rom_asym, leg_speed_asym, duration_seconds])
    return np.array(feats, dtype=np.float32)


def main():
    data = np.load(IN_PATH, allow_pickle=True)
    sequences = data["sequences"]
    labels = data["labels"]
    person_ids = data["person_ids"]
    video_ids = data["video_ids"]
    lengths = data["lengths"]

    features = np.stack([
        extract_features(sequences[i], lengths[i]) for i in range(len(sequences))
    ])

    print("Features shape:", features.shape)
    print("Feature names:", FEATURE_NAMES)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_PATH,
        features=features,
        feature_names=np.array(FEATURE_NAMES),
        labels=labels,
        person_ids=person_ids,
        video_ids=video_ids,
    )
    print("Saved Ex6 features to:", OUT_PATH)


if __name__ == "__main__":
    main()

import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IN_PATH = PROJECT_ROOT / "data" / "processed" / "normalized_data_with_person.npz"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "all_exercises_features.npz"

FPS = 30.0
EXERCISE_IDS = [1, 2, 3, 4, 5, 6]

# Same body-region grouping as extract_ex6_features.py (src/data/joints_names.txt).
JOINT_GROUPS = {
    "trunk": [0, 1, 2, 3, 4, 5],
    "left_arm": [6, 7, 8, 9, 10],
    "right_arm": [11, 12, 13, 14, 15],
    "left_leg": [16, 17, 18, 19, 20],
    "right_leg": [21, 22, 23, 24, 25],
}

MOTION_FEATURE_NAMES = []
for group in JOINT_GROUPS:
    MOTION_FEATURE_NAMES += [f"{group}_rom", f"{group}_peak_speed", f"{group}_jerk"]
MOTION_FEATURE_NAMES += [
    "arm_rom_asymmetry", "arm_peak_speed_asymmetry",
    "leg_rom_asymmetry", "leg_peak_speed_asymmetry",
    "duration_seconds",
]
# Subjects don't overlap across exercises (see README), so exercise_id
# doubles as a stand-in for "which exercise's movement vocabulary and
# difficulty applies here" - a one-hot lets the linear model use it
# without imposing a false ordering on exercise numbers.
EXERCISE_FEATURE_NAMES = [f"exercise_{e}" for e in EXERCISE_IDS]
FEATURE_NAMES = MOTION_FEATURE_NAMES + EXERCISE_FEATURE_NAMES


def compute_velocity(seq):
    vel = np.zeros_like(seq)
    vel[1:] = seq[1:] - seq[:-1]
    return vel


def group_stats(position, velocity, joint_idx):
    pos = position[:, joint_idx, :]
    rom = pos.max(axis=0) - pos.min(axis=0)
    rom_mag = np.linalg.norm(rom, axis=-1).mean()

    speed = np.linalg.norm(velocity[:, joint_idx, :], axis=-1)
    peak_speed = speed.max(axis=0).mean()
    jerk = np.abs(np.diff(speed, axis=0)).mean() if speed.shape[0] > 1 else 0.0

    return rom_mag, peak_speed, jerk


def extract_motion_features(position, velocity):
    group_values = {g: group_stats(position, velocity, idx) for g, idx in JOINT_GROUPS.items()}

    feats = []
    for group in JOINT_GROUPS:
        feats.extend(group_values[group])

    arm_rom_asym = abs(group_values["left_arm"][0] - group_values["right_arm"][0])
    arm_speed_asym = abs(group_values["left_arm"][1] - group_values["right_arm"][1])
    leg_rom_asym = abs(group_values["left_leg"][0] - group_values["right_leg"][0])
    leg_speed_asym = abs(group_values["left_leg"][1] - group_values["right_leg"][1])
    duration_seconds = position.shape[0] / FPS

    feats.extend([arm_rom_asym, arm_speed_asym, leg_rom_asym, leg_speed_asym, duration_seconds])
    return feats


def main():
    data = np.load(IN_PATH, allow_pickle=True)
    sequences = data["sequences"]
    labels = data["labels"]
    person_ids = data["person_ids"]
    exercise_ids = data["exercise_ids"]
    video_ids = data["video_ids"]

    rows = []
    for seq, exercise_id in zip(sequences, exercise_ids):
        position = seq.astype(np.float32)
        velocity = compute_velocity(position)
        motion_feats = extract_motion_features(position, velocity)
        exercise_onehot = [1.0 if exercise_id == e else 0.0 for e in EXERCISE_IDS]
        rows.append(motion_feats + exercise_onehot)

    features = np.array(rows, dtype=np.float32)

    print("Features shape:", features.shape)
    print("Feature names:", FEATURE_NAMES)
    print("Samples per exercise:", dict(zip(*np.unique(exercise_ids, return_counts=True))))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_PATH,
        features=features,
        feature_names=np.array(FEATURE_NAMES),
        labels=labels,
        person_ids=person_ids,
        exercise_ids=exercise_ids,
        video_ids=video_ids,
    )
    print("Saved all-exercises features to:", OUT_PATH)


if __name__ == "__main__":
    main()

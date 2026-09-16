import zipfile
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
import warnings
import re

warnings.filterwarnings('ignore')


def extract_exercise_id_from_folder(folder_name):
    return int(folder_name.replace("Ex", ""))

def extract_person_id_from_video_id(video_id):
    """
    דוגמאות:
    PM_008  -> 8
    PM_105  -> 105
    PM_117a -> 117
    """
    try:
        tail = video_id.split("_")[1]   # למשל 117a
        match = re.match(r"(\d+)", tail)
        if match is None:
            raise ValueError
        return int(match.group(1))
    except (IndexError, ValueError):
        raise ValueError(f"Could not extract person_id from video_id: {video_id}")

def load_joint_sequence_from_zip(zip_path, file_path):
    with zipfile.ZipFile(zip_path, 'r') as z:
        with z.open(file_path) as f:
            return np.load(f)

def match_video_id_to_file(video_id, exercise_folder, zip_file):
    file_30fps = f"{exercise_folder}/{video_id}-30fps.npy"
    if file_30fps in zip_file.namelist():
        return file_30fps

    file_120fps = f"{exercise_folder}/{video_id}-120fps.npy"
    if file_120fps in zip_file.namelist():
        return file_120fps

    return None

def process_dataset(zip_path, csv_path, output_path):
    print("=" * 60)
    print("REHAB24-6 Dataset Processing")
    print("=" * 60)

    print("\n[1/5] Loading segmentation annotations...")
    df = pd.read_csv(csv_path, sep=';')
    print(f"   Loaded {len(df)} repetition annotations")

    sequences = []
    labels = []
    exercise_ids = []
    person_ids = []
    video_ids = []
    directions = []
    lighting = []

    processed_videos = set()
    missing_files = []
    frame_errors = []

    print("\n[2/5] Processing exercise folders...")
    with zipfile.ZipFile(zip_path, 'r') as zip_file:
        all_files = zip_file.namelist()
        exercise_folders = sorted(set([f.split('/')[0] for f in all_files if '/' in f]))

        print(f"   Found exercise folders: {exercise_folders}")

        for exercise_folder in exercise_folders:
            exercise_id = extract_exercise_id_from_folder(exercise_folder)
            print(f"\n   Processing {exercise_folder} (exercise_id={exercise_id})...")

            exercise_rows = df[df['exercise_id'] == exercise_id].copy()

            if len(exercise_rows) == 0:
                print(f"      Warning: No annotations found for {exercise_folder}")
                continue

            for video_id, video_group in exercise_rows.groupby('video_id'):
                file_path = match_video_id_to_file(video_id, exercise_folder, zip_file)

                if file_path is None:
                    missing_files.append((exercise_folder, video_id))
                    print(f"      Warning: File not found for {video_id} in {exercise_folder}")
                    continue

                try:
                    full_sequence = load_joint_sequence_from_zip(zip_path, file_path)
                    processed_videos.add((exercise_folder, video_id))
                except Exception as e:
                    print(f"      Error loading {file_path}: {e}")
                    continue

                person_id = extract_person_id_from_video_id(video_id)

                for _, row in video_group.iterrows():
                    start_frame = int(row['first_frame'])
                    end_frame = int(row['last_frame'])

                    if start_frame < 0 or end_frame >= len(full_sequence):
                        frame_errors.append({
                            'video_id': video_id,
                            'exercise_id': exercise_id,
                            'start': start_frame,
                            'end': end_frame,
                            'max_frames': len(full_sequence)
                        })
                        continue

                    if start_frame > end_frame:
                        frame_errors.append({
                            'video_id': video_id,
                            'exercise_id': exercise_id,
                            'start': start_frame,
                            'end': end_frame,
                            'reason': 'start > end'
                        })
                        continue

                    end_slice = min(end_frame + 1, len(full_sequence))
                    repetition_sequence = full_sequence[start_frame:end_slice]

                    correctness = int(row['correctness'])
                    direction = str(row['cam17_orientation']) if pd.notna(row['cam17_orientation']) else ''

                    lights_on = int(row['lights_on']) if pd.notna(row['lights_on']) else None
                    lighting_str = str(lights_on) if lights_on is not None else ''

                    sequences.append(repetition_sequence)
                    labels.append(correctness)
                    exercise_ids.append(exercise_id)
                    person_ids.append(person_id)
                    video_ids.append(video_id)
                    directions.append(direction)
                    lighting.append(lighting_str)

    print("\n[3/5] Processing summary:")
    print(f"   Processed videos: {len(processed_videos)}")
    print(f"   Missing files: {len(missing_files)}")
    print(f"   Frame errors: {len(frame_errors)}")
    print(f"   Total repetitions extracted: {len(sequences)}")

    if missing_files:
        print(f"\n   Missing files (first 5):")
        for folder, vid in missing_files[:5]:
            print(f"      {folder}/{vid}")

    if frame_errors:
        print(f"\n   Frame errors (first 5):")
        for err in frame_errors[:5]:
            print(f"      {err}")

    print("\n[4/5] Performing sanity checks...")

    assert len(sequences) == len(labels)
    assert len(sequences) == len(exercise_ids)
    assert len(sequences) == len(person_ids)
    assert len(sequences) == len(video_ids)
    assert len(sequences) == len(directions)
    assert len(sequences) == len(lighting)

    print("   [OK] All arrays have matching lengths")

    unique_exercise_ids = set(exercise_ids)
    assert all(1 <= eid <= 6 for eid in unique_exercise_ids)
    print(f"   [OK] Exercise IDs are valid: {sorted(unique_exercise_ids)}")

    unique_labels = set(labels)
    assert unique_labels.issubset({0, 1})
    print(f"   [OK] Labels are binary: {unique_labels}")

    sequences_array = np.array(sequences, dtype=object)
    labels_array = np.array(labels, dtype=np.int32)
    exercise_ids_array = np.array(exercise_ids, dtype=np.int32)
    person_ids_array = np.array(person_ids, dtype=np.int32)
    video_ids_array = np.array(video_ids, dtype=object)
    directions_array = np.array(directions, dtype=object)
    lighting_array = np.array(lighting, dtype=object)

    meta = {
        'joint_names': [f'joint_{i}' for i in range(26)],
        'fps': 30,
        'dataset_name': 'REHAB24-6',
        'num_sequences': len(sequences),
        'num_joints': 26,
        'joint_dim': 4,
        'exercise_ids_present': sorted(list(unique_exercise_ids))
    }

    print("\n" + "=" * 60)
    print("Sample Distribution by Exercise:")
    print("=" * 60)
    exercise_counter = Counter(exercise_ids)
    for ex_id in sorted(exercise_counter.keys()):
        count = exercise_counter[ex_id]
        percentage = 100.0 * count / len(exercise_ids)
        print(f"  Exercise {ex_id}: {count:4d} samples ({percentage:5.2f}%)")

    print("\n" + "=" * 60)
    print("Sample Distribution by Correctness:")
    print("=" * 60)
    label_counter = Counter(labels)
    for label in sorted(label_counter.keys()):
        count = label_counter[label]
        percentage = 100.0 * count / len(labels)
        label_name = "Correct" if label == 1 else "Incorrect"
        print(f"  {label_name} (label={label}): {count:4d} samples ({percentage:5.2f}%)")

    print("\n" + "=" * 60)
    print("Sample Distribution by Person:")
    print("=" * 60)
    person_counter = Counter(person_ids)
    print(f"  Total unique persons: {len(person_counter)}")
    for pid, count in list(sorted(person_counter.items()))[:10]:
        print(f"  Person {pid}: {count} samples")
    if len(person_counter) > 10:
        print("  ...")

    print(f"\nSaving to {output_path}...")
    np.savez(
        output_path,
        sequences=sequences_array,
        labels=labels_array,
        exercise_ids=exercise_ids_array,
        person_ids=person_ids_array,
        video_ids=video_ids_array,
        directions=directions_array,
        lighting=lighting_array,
        meta=meta
    )

    print(f"[OK] Successfully saved {len(sequences)} repetitions to {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    script_dir = Path(__file__).parent
    zip_path = script_dir / "3d_joints.zip"
    csv_path = script_dir / "Segmentation.csv"
    output_path = script_dir.parent / "interim" / "organized_data_30fps_with_person.npz"

    if not zip_path.exists():
        raise FileNotFoundError(f"Zip file not found: {zip_path}")
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    process_dataset(zip_path, csv_path, output_path)
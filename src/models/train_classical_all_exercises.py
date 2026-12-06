import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "all_exercises_features.npz"
MODEL_PATH = PROJECT_ROOT / "models" / "all_exercises_logreg.joblib"
RESULTS_PATH = PROJECT_ROOT / "results" / "all_exercises_loso_results.json"

SEED = 42


def build_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED
        )),
    ])


def main():
    data = np.load(DATA_PATH, allow_pickle=True)
    X = data["features"]
    y = data["labels"].astype(int)
    person_ids = data["person_ids"]
    exercise_ids = data["exercise_ids"]
    feature_names = list(data["feature_names"])

    print("X:", X.shape, "y:", y.shape)
    print("Unique persons:", len(np.unique(person_ids)))
    print("Label distribution:", dict(zip(*np.unique(y, return_counts=True))))

    # Every subject did exactly one exercise (no overlap across exercises -
    # see README), so each LOSO fold's held-out person belongs to a single
    # exercise. That lets us break results down by exercise afterwards even
    # though training pools all 6.
    logo = LeaveOneGroupOut()
    n_folds = logo.get_n_splits(groups=person_ids)

    fold_accs, fold_f1s, fold_persons, fold_baselines, fold_exercises = [], [], [], [], []
    all_y_true, all_y_pred = [], []

    for fold_i, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=person_ids)):
        pipeline = build_pipeline()
        pipeline.fit(X[train_idx], y[train_idx])
        preds = pipeline.predict(X[test_idx])
        y_test = y[test_idx]

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, zero_division=0)
        baseline = max(np.mean(y_test == 1), np.mean(y_test == 0))

        fold_accs.append(acc)
        fold_f1s.append(f1)
        fold_baselines.append(baseline)
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(preds.tolist())

        held_out = np.unique(person_ids[test_idx])[0]
        held_out_exercise = int(np.unique(exercise_ids[test_idx])[0])
        fold_persons.append(str(held_out))
        fold_exercises.append(held_out_exercise)

        if (fold_i + 1) % 10 == 0 or fold_i == n_folds - 1:
            print(f"Fold {fold_i + 1}/{n_folds} done...")

    print("\n=== Leave-One-Subject-Out results (all exercises pooled) ===")
    print(f"Mean accuracy:            {np.mean(fold_accs):.3f} +/- {np.std(fold_accs):.3f}")
    print(f"Mean F1:                  {np.mean(fold_f1s):.3f} +/- {np.std(fold_f1s):.3f}")
    print(f"Mean majority baseline:   {np.mean(fold_baselines):.3f}")
    print(f"Mean delta over baseline: {np.mean(fold_accs) - np.mean(fold_baselines):+.3f}")

    print("\nPer-exercise breakdown (each fold's held-out subject did exactly one exercise):")
    by_exercise = defaultdict(lambda: {"acc": [], "f1": [], "baseline": []})
    for acc, f1, baseline, ex in zip(fold_accs, fold_f1s, fold_baselines, fold_exercises):
        by_exercise[ex]["acc"].append(acc)
        by_exercise[ex]["f1"].append(f1)
        by_exercise[ex]["baseline"].append(baseline)

    per_exercise_summary = {}
    for ex in sorted(by_exercise):
        accs = by_exercise[ex]["acc"]
        f1s = by_exercise[ex]["f1"]
        baselines = by_exercise[ex]["baseline"]
        delta = float(np.mean(accs) - np.mean(baselines))
        per_exercise_summary[ex] = {
            "n_subjects": len(accs),
            "mean_accuracy": float(np.mean(accs)),
            "mean_f1": float(np.mean(f1s)),
            "mean_majority_baseline": float(np.mean(baselines)),
            "mean_delta_over_baseline": delta,
        }
        print(f"  Exercise {ex} (n_subjects={len(accs)}): acc={np.mean(accs):.3f} "
              f"f1={np.mean(f1s):.3f} baseline={np.mean(baselines):.3f} delta={delta:+.3f}")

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
        "model": "logistic_regression_all_exercises",
        "n_folds": n_folds,
        "mean_accuracy": float(np.mean(fold_accs)),
        "std_accuracy": float(np.std(fold_accs)),
        "mean_f1": float(np.mean(fold_f1s)),
        "std_f1": float(np.std(fold_f1s)),
        "mean_majority_baseline": float(np.mean(fold_baselines)),
        "mean_delta_over_baseline": float(np.mean(fold_accs) - np.mean(fold_baselines)),
        "per_exercise": per_exercise_summary,
        "per_fold": [
            {"held_out_person": p, "exercise_id": e, "accuracy": a, "f1": f,
             "majority_baseline": b, "delta": a - b}
            for p, e, a, f, b in zip(
                fold_persons, fold_exercises, fold_accs, fold_f1s, fold_baselines
            )
        ],
        "confusion_matrix": confusion_matrix(all_y_true, all_y_pred).tolist(),
        "classification_report": report,
    }, indent=2))
    print("\nSaved LOSO results to:", RESULTS_PATH)

    final_pipeline = build_pipeline()
    final_pipeline.fit(X, y)

    coefs = final_pipeline.named_steps["clf"].coef_[0]
    print("\nFinal model coefficients (standardized features, sorted by |coef|):")
    for name, coef in sorted(zip(feature_names, coefs), key=lambda t: -abs(t[1])):
        print(f"  {name:28s} {coef:+.3f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final_pipeline, "feature_names": feature_names}, MODEL_PATH)
    print("\nSaved deployment model to:", MODEL_PATH)


if __name__ == "__main__":
    main()

"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes classifier training, hyperparameter tuning,
five-fold cross-validation, model selection, and evaluation

@author: CO2 (100564748, 100564746, 100564744, and 100564727)
@date:   25/11/2026
"""

import argparse
import json
from pathlib import Path
from string import ascii_uppercase
from time import perf_counter
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score, recall_score)
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from knn import KNNClassifier
from landmark_extraction import LANDMARK_COLUMNS
from preprocessing import (FEATURE_NAMES, clean_data, engineer_features,
                           fit_model, predict_model, save_model)

ROOT = Path(__file__).resolve().parent
SEED = 42
LABELS = list(ascii_uppercase)
# Each classifier has at least two hyperparameters varied. Baselines use the
# constructor defaults, with only random_state fixed for reproducibility.
PARAMETER_GRIDS = {
    "knn": {"n_neighbors": [3, 5, 7], "p": [1, 2]},
    "decision_tree": {"criterion": ["gini", "entropy"], "max_depth": [None, 5, 10]},
    "mlp": {"hidden_layer_sizes": [(32,), (64,), (100,)], "activation": ["relu", "tanh"]},
}


def make_classifier(name, parameters):
    """Build a fresh, unfitted classifier for each independent training fold."""
    if name == "knn":
        return KNNClassifier(**parameters)
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=SEED, **parameters)
    if name == "mlp":
        return MLPClassifier(random_state=SEED, **parameters)
    raise ValueError(f"Unknown classifier: {name}")


def evaluate(labels, predictions):
    """Use the same multiclass metrics for all classifiers, including our k-NN."""
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_recall": float(recall_score(labels, predictions, labels=LABELS,
                                           average="macro", zero_division=0)),
        "macro_f1": float(f1_score(labels, predictions, labels=LABELS,
                                   average="macro", zero_division=0)),
    }


def cross_validate(name, parameters, raw, labels, folds):
    """Fit a new scaler and classifier inside each of the same five folds."""
    scores, convergence_warnings = [], 0
    started = perf_counter()
    for train_index, valid_index in folds:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            bundle = fit_model(raw[train_index], labels[train_index],
                               make_classifier(name, parameters))
        convergence_warnings += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        predictions = predict_model(bundle, raw[valid_index])
        scores.append(evaluate(labels[valid_index], predictions))
    result = {"parameters": json.dumps(parameters, sort_keys=True),
              "cv_seconds": perf_counter() - started,
              "convergence_warnings": convergence_warnings}
    for metric in scores[0]:
        values = [score[metric] for score in scores]
        result[f"cv_{metric}"] = float(np.mean(values))
        result[f"std_{metric}"] = float(np.std(values))
    return result


def describe_data(original, cleaned, removed, results_dir):
    """Save class counts, raw ranges, cleaning reasons and readable plots."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from string import ascii_uppercase
    from landmark_extraction import LANDMARK_COLUMNS
    from preprocessing import FEATURE_NAMES, engineer_features

    LABELS = list(ascii_uppercase)
    removed.to_csv(results_dir / "removed_rows.csv", index=False)
    counts = pd.DataFrame({
        "before": original["label"].value_counts().reindex(LABELS, fill_value=0),
        "after": cleaned["label"].value_counts().reindex(LABELS, fill_value=0),
    })
    counts.index.name = "label"
    counts.to_csv(results_dir / "class_distribution.csv")
    counts.plot.bar(figsize=(12, 4), rot=0)
    plt.ylabel("Number of images")
    plt.title("Class distribution before and after cleaning")
    plt.tight_layout()
    plt.savefig(results_dir / "class_distribution.png", dpi=160)
    plt.close()
    ranges = cleaned[LANDMARK_COLUMNS].agg(["min", "max", "mean", "std"]).T
    ranges.to_csv(results_dir / "raw_feature_statistics.csv")
    features = engineer_features(cleaned[LANDMARK_COLUMNS].to_numpy())
    pd.DataFrame(features, columns=FEATURE_NAMES).describe().T.to_csv(
        results_dir / "engineered_feature_statistics.csv")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(ranges["min"].to_numpy(), label="Minimum")
    ax.plot(ranges["max"].to_numpy(), label="Maximum")
    ax.set(xlabel="Raw feature index (x0, y0, z0, ..., z20)", ylabel="Coordinate value",
           title="Landmark coordinate ranges after cleaning")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "feature_ranges.png", dpi=160)
    plt.close(fig)


def plot_comparison(summary, cv_results, results_dir):
    """Plot baseline/tuned CV scores and final train/test performance."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    positions = np.arange(len(summary))
    width = 0.35
    axes[0].bar(positions - width / 2, summary["baseline_cv_macro_f1"], width, label="Default CV")
    axes[0].bar(positions + width / 2, summary["best_cv_macro_f1"], width, label="Tuned CV")
    axes[1].bar(positions - width / 2, summary["train_macro_f1"], width, label="Training")
    axes[1].bar(positions + width / 2, summary["test_macro_f1"], width, label="Test")
    for ax in axes:
        ax.set_xticks(positions, summary["classifier"])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Macro F1")
        ax.legend()
    axes[0].set_title("Five-fold cross-validation on training data")
    axes[1].set_title("Refitted classifiers")
    fig.tight_layout()
    fig.savefig(results_dir / "classifier_comparison.png", dpi=160)
    plt.close(fig)
    for name in PARAMETER_GRIDS:
        rows = cv_results[cv_results["classifier"] == name]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.errorbar(range(len(rows)), rows["cv_macro_f1"], yerr=rows["std_macro_f1"],
                    fmt="o", capsize=4)
        ax.set(xlabel="Configuration number (see cv_results.csv)", ylabel="CV macro F1",
               title=f"{name}: all tested hyperparameter settings")
        ax.set_xticks(range(len(rows)), rows["configuration"].astype(str))
        fig.tight_layout()
        fig.savefig(results_dir / f"{name}_tuning.png", dpi=160)
        plt.close(fig)


def clean_folder_splits(original):
    """Clean train and test independently and reject overlap between folders."""
    if "split" not in original or set(original["split"]) != {"train", "test"}:
        raise ValueError("Expected train and test folder labels. Run landmark_extraction.py again.")
    if "image_sha256" not in original or original["image_sha256"].isna().any():
        raise ValueError("Missing image hashes. Run landmark_extraction.py again.")
    by_hash = original.groupby("image_sha256")
    if by_hash["split"].nunique().gt(1).any():
        raise ValueError("Identical image content in train and test. Check the source folders.")

    clean_parts, removed_parts = [], []
    for split, rows in original.groupby("split", sort=False):
        # Exclude every copy of a photo assigned contradictory letters within this folder.
        conflict = rows.groupby("image_sha256")["label"].transform("nunique").gt(1)
        ambiguous = rows.loc[conflict, ["filename", "student_id", "label"]].copy()
        ambiguous["reason"] = "conflicting_labels_same_image"
        clean, removed = clean_data(rows.loc[~conflict])
        clean_parts.append(clean)
        removed_parts.extend([removed.assign(split=split), ambiguous.assign(split=split)])

    cleaned = pd.concat(clean_parts, ignore_index=True)
    if cleaned.duplicated(LANDMARK_COLUMNS).any():
        # clean_data already removed exact duplicate vectors inside each folder.
        raise ValueError("Identical hand landmarks in train and test. Check the source folders.")
    return cleaned, pd.concat(removed_parts, ignore_index=True)


def train_and_evaluate(csv_path, data_dir, models_dir, results_dir, test_student=None):
    """Tune on training images and evaluate using the held-out test set."""
    data_dir, models_dir, results_dir = map(Path, (data_dir, models_dir, results_dir))
    for folder in (data_dir, models_dir, results_dir):
        folder.mkdir(parents=True, exist_ok=True)
    original = pd.read_csv(csv_path, dtype={"student_id": str})
    fixed_split = "split" in original
    if fixed_split:
        if test_student is not None:
            raise ValueError("--test-student requires features without a fixed train/test split.")
        cleaned, removed = clean_folder_splits(original)
    else:
        cleaned, removed = clean_data(original)
    cleaned.to_csv(data_dir / "cleaned_features.csv", index=False)
    describe_data(original, cleaned, removed, results_dir)
    raw = cleaned[LANDMARK_COLUMNS].to_numpy(dtype=float)
    labels = cleaned["label"].to_numpy()
    if fixed_split:
        train_index = np.flatnonzero(cleaned["split"] == "train")
        test_index = np.flatnonzero(cleaned["split"] == "test")
        split_description = "Fixed train/test folders; stratified five-fold validation within train"
    else:
        counts = cleaned["label"].value_counts()
        if set(counts.index) != set(LABELS):
            raise ValueError("Usable images for every letter A-Z are required.")
        if test_student is None:
            if counts.min() < 8:
                raise ValueError("Need at least 8 usable images per letter for an 80/20 split and five folds.")
            train_index, test_index = train_test_split(np.arange(len(cleaned)), test_size=0.2,
                                                      stratify=labels, random_state=SEED)
            split_description = "Stratified 80/20 image split, random_state=42"
        else:
            test_index = np.flatnonzero(cleaned["student_id"].to_numpy() == str(test_student))
            train_index = np.flatnonzero(cleaned["student_id"].to_numpy() != str(test_student))
            if not len(test_index):
                raise ValueError(f"No usable images for held-out student {test_student}.")
            split_description = f"Student {test_student} held out; other students used for training"
    train_raw, test_raw = raw[train_index], raw[test_index]
    train_labels, test_labels = labels[train_index], labels[test_index]
    training_counts = pd.Series(train_labels).value_counts().reindex(LABELS, fill_value=0)
    if training_counts.min() < 5 or set(test_labels) != set(LABELS):
        raise ValueError("Need all A-Z in test and at least 5 training examples per letter.")
    # Reuse the same validation rows for every parameter setting.
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(
        train_raw, train_labels))
    manifest = cleaned[["filename", "student_id", "label"]].copy()
    manifest["split"] = "train"
    manifest.loc[test_index, "split"] = "test"
    manifest["validation_fold"] = pd.Series(pd.NA, index=manifest.index, dtype="Int64")
    for fold, (_, valid) in enumerate(folds, 1):
        manifest.loc[train_index[valid], "validation_fold"] = fold
    manifest.to_csv(results_dir / "split_manifest.csv", index=False)
    # These features have no fitted statistics. The scaler stays in each fold.
    engineered = pd.DataFrame(engineer_features(raw), columns=FEATURE_NAMES)
    engineered.insert(0, "label", labels)
    engineered.insert(0, "filename", cleaned["filename"])
    engineered.to_csv(data_dir / "engineered_features.csv", index=False)
    all_cv, summaries, bundles = [], [], {}
    for name, grid in PARAMETER_GRIDS.items():
        print(f"\n{name}: evaluating default settings and tuning two hyperparameters", flush=True)
        default = make_classifier(name, {}).get_params()
        parameter_names = list(grid)
        configurations = [{key: default[key] for key in parameter_names}]
        for parameters in ParameterGrid(grid):
            if parameters not in configurations:
                configurations.append(parameters)
        model_results = []
        for number, parameters in enumerate(configurations):
            result = cross_validate(name, parameters, train_raw, train_labels, folds)
            result.update(classifier=name, configuration=number, is_baseline=(number == 0))
            model_results.append(result)
            all_cv.append(result)
            print(f"  {number}: {parameters}, CV macro F1={result['cv_macro_f1']:.4f}", flush=True)
        # Stable ordering keeps the baseline when several settings have equal CV.
        best_index = max(range(len(model_results)), key=lambda i: model_results[i]["cv_macro_f1"])
        best_parameters = configurations[best_index]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            bundle = fit_model(train_raw, train_labels, make_classifier(name, best_parameters))
        bundle.update(classifier_name=name, best_parameters=best_parameters,
                      cv_macro_f1=model_results[best_index]["cv_macro_f1"],
                      split_description=split_description)
        bundles[name] = bundle
        save_model(bundle, models_dir / f"{name}.pkl")
        summary = {"classifier": name, "best_parameters": json.dumps(best_parameters),
                   "baseline_cv_macro_f1": model_results[0]["cv_macro_f1"],
                   "best_cv_macro_f1": model_results[best_index]["cv_macro_f1"],
                   "fit_convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught)}
        summaries.append(summary)

    # Pick the winner before looking at any test scores.
    winner = max(bundles, key=lambda name: bundles[name]["cv_macro_f1"])
    save_model(bundles[winner], models_dir / "best_model.pkl")
    for summary in summaries:
        name = summary["classifier"]
        bundle = bundles[name]
        for split, X, y in (("train", train_raw, train_labels), ("test", test_raw, test_labels)):
            started = perf_counter()
            predictions = predict_model(bundle, X)
            summary[f"{split}_prediction_seconds"] = perf_counter() - started
            summary.update({f"{split}_{key}": value for key, value in evaluate(y, predictions).items()})
            report = classification_report(y, predictions, labels=LABELS,
                                           output_dict=True, zero_division=0)
            pd.DataFrame(report).T.to_csv(results_dir / f"{name}_{split}_report.csv")
            frame_indices = train_index if split == "train" else test_index
            predictions_frame = cleaned.loc[frame_indices, ["filename", "student_id", "label"]].copy()
            predictions_frame["prediction"] = predictions
            predictions_frame.to_csv(results_dir / f"{name}_{split}_predictions.csv", index=False)
            fig, ax = plt.subplots(figsize=(10, 10))
            display = ConfusionMatrixDisplay.from_predictions(y, predictions, labels=LABELS,
                ax=ax, cmap="Blues", colorbar=False, values_format="d")
            ax.set_title(f"{name}: {split} confusion matrix")
            pd.DataFrame(display.confusion_matrix, index=LABELS, columns=LABELS).to_csv(
                results_dir / f"{name}_{split}_confusion.csv")
            fig.tight_layout()
            fig.savefig(results_dir / f"{name}_{split}_confusion.png", dpi=160)
            plt.close(fig)
    summary = pd.DataFrame(summaries)
    cv_results = pd.DataFrame(all_cv)
    summary.to_csv(results_dir / "model_comparison.csv", index=False)
    cv_results.to_csv(results_dir / "cv_results.csv", index=False)
    importance = pd.Series(bundles["decision_tree"]["classifier"].feature_importances_,
                           index=FEATURE_NAMES).sort_values(ascending=False)
    importance.rename("importance").to_csv(results_dir / "feature_importance.csv")
    importance.head(15).sort_values().plot.barh(figsize=(8, 6), title="Decision Tree feature importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(results_dir / "feature_importance.png", dpi=160)
    plt.close()
    plot_comparison(summary, cv_results, results_dir)
    details = {"seed": SEED, "split": split_description, "original_rows": len(original),
               "usable_rows": len(cleaned), "removed_rows": len(removed),
               "train_rows": len(train_index), "test_rows": len(test_index),
               "best_classifier": winner, "selection_metric": "five-fold CV macro F1",
               "feature_count": len(FEATURE_NAMES),
               "convergence_warnings": int(cv_results["convergence_warnings"].sum()
                                           + summary["fit_convergence_warnings"].sum())}
    (results_dir / "run_summary.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print("\n" + summary.to_string(index=False))
    print(f"\nSelected by training CV: {winner}. Model saved to {models_dir / 'best_model.pkl'}")
    if details["convergence_warnings"]:
        print("Some MLP fits reached the iteration limit. Counts are recorded in the CSV results.")
    return summary


def main():
    """Expose the coursework pipeline with project-relative defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "data/features.csv")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--test-student", help="Hold out one student when using features without a fixed split")
    args = parser.parse_args()
    if not args.features.is_file():
        parser.error("Missing feature CSV. First run python landmark_extraction.py")
    try:
        train_and_evaluate(args.features, args.data_dir, args.models_dir,
                           args.results_dir, args.test_student)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

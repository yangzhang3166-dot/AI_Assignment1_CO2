"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Data cleaning, feature engineering, and model persistence

@author: CO2 (100564748, 100564746, 100564744, and 100564727)
@date:   2/12/2026
"""

#Prepare data for training and prediction. Do not fit with test data.


from pathlib import Path
import pickle
from string import ascii_uppercase

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from landmark_extraction import LANDMARK_COLUMNS

# Keep feature names in the same order as the values made below.
FEATURE_NAMES = [f"normalised_{name}" for name in LANDMARK_COLUMNS]
FEATURE_NAMES += [f"wrist_to_tip_{tip}" for tip in (4, 8, 12, 16, 20)]
FEATURE_NAMES += [f"tip_distance_{a}_{b}" for a, b in ((4, 8), (8, 12), (12, 16), (16, 20))]


def engineer_features(raw):
    # Move and scale the hand points. Add nine finger distances.
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 63 or not np.isfinite(raw).all():
        raise ValueError("Expected finite landmark data with shape (samples, 63).")
    points = raw.reshape(-1, 21, 3)
    # Move each hand so its wrist is at position zero.
    centred = points - points[:, :1, :]
    # A fixed sample-based transform needs no dataset statistics or class labels.
    # Use the longest point distance to give each hand one size.
    scale = np.linalg.norm(centred, axis=2).max(axis=1)
    if np.any(scale < 1e-6):
        raise ValueError("A hand has no usable size (zero/degenerate landmarks).")
    normalised = centred / scale[:, None, None]
    # Get the five finger tip points.
    tips = normalised[:, [4, 8, 12, 16, 20], :]
    lengths = np.linalg.norm(tips, axis=2)
    gaps = np.linalg.norm(tips[:, 1:, :] - tips[:, :-1, :], axis=2)
    return np.column_stack([normalised.reshape(-1, 63), lengths, gaps])


def clean_data(frame):
    # Remove bad rows and repeats using fixed rules. Keep a list of removed rows.
    # Do not set limits from the full data. Check hand size and depth with fixed
    # rules. Keep signs that look unusual if the data is still valid.
    required = ["filename", "student_id", "label"] + LANDMARK_COLUMNS
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")
    frame = frame.copy().reset_index(drop=True)
    values = frame[LANDMARK_COLUMNS].apply(pd.to_numeric, errors="coerce").to_numpy()
    reasons = np.full(len(frame), "", dtype=object)
    # Mark rows with missing or invalid landmark numbers.
    invalid = ~np.isfinite(values).all(axis=1)
    reasons[invalid] = "missing_or_nonfinite"
    labels = frame["label"].astype(str)
    reasons[(reasons == "") & ~labels.isin(list(ascii_uppercase))] = "invalid_label"
    # A zero row can mean that no hand was found.
    zeros = np.all(values == 0, axis=1)
    if "detected" in frame:
        zeros |= pd.to_numeric(frame["detected"], errors="coerce").fillna(0).to_numpy() != 1
    reasons[(reasons == "") & zeros] = "no_hand_detected"
    points = values.reshape(-1, 21, 3)
    # Compare hand width and depth to find unusual shapes.
    xy_span = np.ptp(points[:, :, :2], axis=1).max(axis=1)
    z_span = np.ptp(points[:, :, 2], axis=1)
    outlier = (xy_span < 1e-6) | (z_span > 5 * np.maximum(xy_span, 1e-6))
    reasons[(reasons == "") & outlier] = "geometric_outlier"
    # Exact landmark duplicates must not end up on opposite sides of a split.
    # Remember images and landmark rows to find repeats.
    seen_vectors, seen_images = {}, {}
    for i in range(len(frame)):
        if reasons[i]:
            continue
        key = tuple(values[i])
        digest = str(frame.at[i, "image_sha256"]) if "image_sha256" in frame else ""
        digest = "" if digest == "nan" else digest
        matches = [seen_vectors[key]] if key in seen_vectors else []
        if digest and digest in seen_images:
            matches.append(seen_images[digest])
        if any(labels.iloc[j] != labels.iloc[i] for j in matches):
            raise ValueError(f"Conflicting labels for duplicate image/landmarks: {frame.at[i, 'filename']}")
        if matches:
            reasons[i] = "duplicate"
        # Remember both identifiers even for removed duplicates, so a chain of
        # repeated hashes/vectors cannot leave another copy in the dataset.
        seen_vectors.setdefault(key, i)
        if digest:
            seen_images.setdefault(digest, i)
    frame[LANDMARK_COLUMNS] = values
    removed = frame.loc[reasons != "", ["filename", "student_id", "label"]].copy()
    removed["reason"] = reasons[reasons != ""]
    cleaned = frame.loc[reasons == ""].reset_index(drop=True)
    if cleaned.empty:
        raise ValueError("No usable rows remain after cleaning.")
    return cleaned, removed


def fit_model(raw, labels, classifier):
    # Fit the scaler and classifier with this training fold only.
    features = engineer_features(raw)
    scaler = StandardScaler()
    # Learn the scale values from this training fold.
    scaled = scaler.fit_transform(features)
    classifier.fit(scaled, labels)
    return {"version": 1, "scaler": scaler, "classifier": classifier,
            "feature_names": FEATURE_NAMES, "classes": sorted(set(labels))}


def predict_model(bundle, raw):
    # Use the saved steps before making a prediction.
    # Use the saved scale so prediction matches training.
    scaled = bundle["scaler"].transform(engineer_features(raw))
    return bundle["classifier"].predict(scaled)


def save_model(bundle, path):
    # Save the model and its scaler.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        pickle.dump(bundle, stream)


def load_model(path):
    # Load a model from this project.
    with Path(path).open("rb") as stream:
        bundle = pickle.load(stream)
    if bundle.get("version") != 1 or bundle.get("feature_names") != FEATURE_NAMES:
        raise ValueError("This model uses an incompatible feature representation.")
    return bundle

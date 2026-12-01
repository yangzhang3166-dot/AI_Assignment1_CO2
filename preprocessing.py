"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes a State class for Task 1

@author: CO2 (100564748, 100564746, 100564744, and 100564727)
@date:   25/11/2026
"""

"""Shared preparation for training and prediction, without fitting on test data."""

from pathlib import Path
import pickle
from string import ascii_uppercase

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from landmark_extraction import LANDMARK_COLUMNS

FEATURE_NAMES = [f"normalised_{name}" for name in LANDMARK_COLUMNS]
FEATURE_NAMES += [f"wrist_to_tip_{tip}" for tip in (4, 8, 12, 16, 20)]
FEATURE_NAMES += [f"tip_distance_{a}_{b}" for a, b in ((4, 8), (8, 12), (12, 16), (16, 20))]


def engineer_features(raw):
    """Remove translation/scale and add nine distances describing finger positions."""
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 63 or not np.isfinite(raw).all():
        raise ValueError("Expected finite landmark data with shape (samples, 63).")
    points = raw.reshape(-1, 21, 3)
    centred = points - points[:, :1, :]
    # A fixed sample-based transform needs no dataset statistics or class labels.
    scale = np.linalg.norm(centred, axis=2).max(axis=1)
    if np.any(scale < 1e-6):
        raise ValueError("A hand has no usable size (zero/degenerate landmarks).")
    normalised = centred / scale[:, None, None]
    tips = normalised[:, [4, 8, 12, 16, 20], :]
    lengths = np.linalg.norm(tips, axis=2)
    gaps = np.linalg.norm(tips[:, 1:, :] - tips[:, :-1, :], axis=2)
    return np.column_stack([normalised.reshape(-1, 63), lengths, gaps])


def clean_data(frame):
    """Remove invalid rows and duplicates using fixed rules, with an audit trail.

    We avoid statistical outlier cutoffs fitted to the whole dataset. Geometric
    checks flag collapsed hands and extreme depth estimates without learning any
    thresholds from test data. Unusual but valid signs stay in the collection.
    """
    required = ["filename", "student_id", "label"] + LANDMARK_COLUMNS
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")
    frame = frame.copy().reset_index(drop=True)
    values = frame[LANDMARK_COLUMNS].apply(pd.to_numeric, errors="coerce").to_numpy()
    reasons = np.full(len(frame), "", dtype=object)
    invalid = ~np.isfinite(values).all(axis=1)
    reasons[invalid] = "missing_or_nonfinite"
    labels = frame["label"].astype(str)
    reasons[(reasons == "") & ~labels.isin(list(ascii_uppercase))] = "invalid_label"
    zeros = np.all(values == 0, axis=1)
    if "detected" in frame:
        zeros |= pd.to_numeric(frame["detected"], errors="coerce").fillna(0).to_numpy() != 1
    reasons[(reasons == "") & zeros] = "no_hand_detected"
    points = values.reshape(-1, 21, 3)
    xy_span = np.ptp(points[:, :, :2], axis=1).max(axis=1)
    z_span = np.ptp(points[:, :, 2], axis=1)
    outlier = (xy_span < 1e-6) | (z_span > 5 * np.maximum(xy_span, 1e-6))
    reasons[(reasons == "") & outlier] = "geometric_outlier"
    # Exact landmark duplicates must not end up on opposite sides of a split.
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
    """Fit scaling on this training fold only, then fit its classifier."""
    features = engineer_features(raw)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    classifier.fit(scaled, labels)
    return {"version": 1, "scaler": scaler, "classifier": classifier,
            "feature_names": FEATURE_NAMES, "classes": sorted(set(labels))}


def predict_model(bundle, raw):
    """Apply exactly the saved feature transformation before predicting."""
    scaled = bundle["scaler"].transform(engineer_features(raw))
    return bundle["classifier"].predict(scaled)


def save_model(bundle, path):
    """Save the classifier together with its fitted preprocessing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        pickle.dump(bundle, stream)


def load_model(path):
    """Load one of this project's model bundles."""
    with Path(path).open("rb") as stream:
        bundle = pickle.load(stream)
    if bundle.get("version") != 1 or bundle.get("feature_names") != FEATURE_NAMES:
        raise ValueError("This model uses an incompatible feature representation.")
    return bundle

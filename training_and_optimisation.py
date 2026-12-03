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

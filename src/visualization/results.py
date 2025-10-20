import warnings

import joblib
import matplotlib.pyplot as plt
import shap


def visualize_global_shap_summary(
    artifacts_path: str = "explanations/global_explanations_stratified.pkl",
    max_display: int = 20,
    figsize: tuple = (12, 8),
) -> dict:
    """
    Create elegant SHAP summary plot visualization.
    Args:
        artifacts_path: Path to global explanations artifacts
        max_display: Maximum number of features to display
        figsize: Figure size for the plot
    Returns:
        Loaded global artifacts for further use
    """
    warnings.filterwarnings("ignore", category=FutureWarning)

    global_artifacts = joblib.load(artifacts_path)

    shap_values = global_artifacts["shap_values_sample"]
    X_sample = global_artifacts["X_sample"]

    plt.figure(figsize=figsize)

    shap.summary_plot(
        shap_values, X_sample, max_display=max_display, show=False
    )

    plt.title(
        "SHAP Feature Impact Summary", fontsize=16, fontweight="bold", pad=20
    )
    plt.xlabel("SHAP Value (Impact on Model Output)", fontsize=12)
    plt.tight_layout()
    plt.show()

    return global_artifacts


def visualize_positive_class_summary(
    artifacts_path: str = "explanations/positive_class_explanations.pkl",
    max_display: int = 20,
    figsize: tuple = (12, 8),
) -> dict:
    """
    Create elegant SHAP summary plot for positive class only.
    Args:
        artifacts_path: Path to positive class explanations artifacts
        max_display: Maximum number of features to display
        figsize: Figure size for the plot
    Returns:
        Loaded positive class artifacts for further use
    """
    warnings.filterwarnings("ignore", category=FutureWarning)

    positive_artifacts = joblib.load(artifacts_path)

    shap_values = positive_artifacts["shap_values_sample"]
    X_sample = positive_artifacts["X_sample"]

    plt.figure(figsize=figsize)

    shap.summary_plot(
        shap_values, X_sample, max_display=max_display, show=False
    )

    plt.title(
        "SHAP Feature Impact Summary - Positive Class Only",
        fontsize=16,
        fontweight="bold",
        pad=20,
    )
    plt.xlabel("SHAP Value (Impact on Model Output)", fontsize=12)
    plt.tight_layout()
    plt.show()

    return positive_artifacts

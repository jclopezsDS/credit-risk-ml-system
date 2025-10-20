import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from evidently import DataDefinition, Report
from evidently.presets import DataDriftPreset


def initialize_drift_detector(
    train_data_path: str = "data_selected_features_02/application_train_selected.pkl",
    sample_size: int = 5000,
    random_state: int = 42,
) -> dict:
    """
    Initialize comprehensive Evidently AI drift detection system for production monitoring.
    Args:
        train_data_path: Path to training data pickle file for reference distribution
        sample_size: Sample size for reference data baseline
        random_state: Random seed for reproducible sampling
    Returns:
        Complete drift detector configuration containing reference data,
        data definitions, report objects, feature statistics, and thresholds
    Raises:
        FileNotFoundError: If training data file doesn't exist
        ValueError: If sample_size exceeds available data
    """
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    print("DRIFT DETECTION SYSTEM INITIALIZATION")
    print("=" * 50)

    try:
        train_data = joblib.load(train_data_path)
        print(
            f"Training data loaded successfully: {train_data.shape[0]:,} rows, {train_data.shape[1]:,} columns"
        )
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Training data not found at: {train_data_path}"
        )

    X_train = train_data.drop("TARGET", axis=1)

    effective_sample_size = min(sample_size, len(X_train))
    reference_sample = X_train.sample(
        n=effective_sample_size, random_state=random_state
    )

    print(
        f"Reference sample created: {len(reference_sample):,} rows ({effective_sample_size / len(X_train):.1%} of training data)"
    )

    feature_names = list(reference_sample.columns)
    numerical_features = reference_sample.select_dtypes(
        include=[np.number]
    ).columns.tolist()
    categorical_features = reference_sample.select_dtypes(
        exclude=[np.number]
    ).columns.tolist()

    print("Feature analysis completed:")
    print(f"  - Total features: {len(feature_names):,}")
    print(
        f"  - Numerical features: {len(numerical_features):,} ({len(numerical_features) / len(feature_names):.1%})"
    )
    print(
        f"  - Categorical features: {len(categorical_features):,} ({len(categorical_features) / len(feature_names):.1%})"
    )

    data_definition = DataDefinition(
        numerical_columns=numerical_features,
        categorical_columns=categorical_features
        if categorical_features
        else None,
    )

    drift_report = Report(metrics=[DataDriftPreset()])

    memory_usage_mb = reference_sample.memory_usage(deep=True).sum() / 1024**2

    drift_config = {
        "reference_data": reference_sample,
        "data_definition": data_definition,
        "drift_report": drift_report,
        "feature_stats": {
            "total_features": len(feature_names),
            "numerical_features": len(numerical_features),
            "categorical_features": len(categorical_features),
            "reference_size": len(reference_sample),
            "feature_names": feature_names,
            "memory_usage_mb": round(memory_usage_mb, 2),
            "sample_ratio": round(effective_sample_size / len(X_train), 4),
        },
        "drift_thresholds": {
            "max_drifted_features": 0.3,
            "psi_threshold": 0.2,
            "ks_threshold": 0.05,
            "chi2_threshold": 0.05,
            "drift_score_threshold": 0.1,
        },
        "metadata": {
            "created_timestamp": pd.Timestamp.now().isoformat(),
            "training_data_path": train_data_path,
            "random_state": random_state,
            "evidently_version": "0.4.0",
        },
    }

    os.makedirs("drift_monitoring", exist_ok=True)

    print("Persisting drift monitoring artifacts:")

    joblib.dump(drift_config, "drift_monitoring/drift_detector_config.pkl")
    print("  - Configuration saved: drift_detector_config.pkl")

    reference_sample.to_parquet(
        "drift_monitoring/reference_data.parquet", compression="snappy"
    )
    print(
        f"  - Reference data saved: reference_data.parquet ({memory_usage_mb:.1f}MB)"
    )

    column_mapping = {
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "total_features": len(feature_names),
        "feature_names": feature_names,
        "thresholds": drift_config["drift_thresholds"],
        "metadata": drift_config["metadata"],
    }

    with open("drift_monitoring/column_mapping.json", "w") as f:
        json.dump(column_mapping, f, indent=2)
    print("  - Column mapping saved: column_mapping.json")

    print("\nDRIFT DETECTION SYSTEM SUMMARY")
    print(f"Reference baseline: {len(reference_sample):,} samples")
    print(f"Feature coverage: {len(feature_names):,} total features")
    print(
        f"Detection thresholds: KS={drift_config['drift_thresholds']['ks_threshold']}, PSI={drift_config['drift_thresholds']['psi_threshold']}"
    )
    print(
        f"Maximum drift tolerance: {drift_config['drift_thresholds']['max_drifted_features']:.0%} of features"
    )
    print("System status: READY FOR PRODUCTION")

    return drift_config


def create_reference_distributions(
    drift_config_path: str = "drift_monitoring/drift_detector_config.pkl",
    bins: int = 30,
    density: bool = True,
) -> dict:
    """
    Create comprehensive baseline feature distributions from training data for drift detection.
    Args:
        drift_config_path: Path to drift detector configuration file
        bins: Number of histogram bins for distribution analysis
        density: Whether to normalize histogram densities
    Returns:
        Complete reference distributions containing statistical baselines,
        histograms, and feature quality metrics
    Raises:
        FileNotFoundError: If drift configuration file doesn't exist
        KeyError: If required keys are missing from drift configuration
    """
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    print("REFERENCE DISTRIBUTIONS GENERATION")
    print("=" * 50)

    try:
        drift_config = joblib.load(drift_config_path)
        print(
            f"Drift configuration loaded successfully from: {drift_config_path}"
        )
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Drift configuration not found at: {drift_config_path}"
        )

    reference_data = drift_config["reference_data"]
    feature_names = drift_config["feature_stats"]["feature_names"]

    print(
        f"Processing {len(feature_names):,} features from {len(reference_data):,} reference samples"
    )

    reference_distributions = {}
    feature_processing_stats = {
        "successful": 0,
        "with_nulls": 0,
        "zero_variance": 0,
        "high_skew": 0,
    }

    for idx, feature in enumerate(feature_names, 1):
        if idx % 50 == 0 or idx == len(feature_names):
            print(
                f"  Processing feature {idx:,}/{len(feature_names):,} ({idx / len(feature_names):.1%})"
            )

        feature_data = reference_data[feature].dropna()

        if len(feature_data) == 0:
            continue

        try:
            distribution_stats = {
                "mean": float(feature_data.mean()),
                "std": float(feature_data.std()),
                "min": float(feature_data.min()),
                "max": float(feature_data.max()),
                "median": float(feature_data.median()),
                "q25": float(feature_data.quantile(0.25)),
                "q75": float(feature_data.quantile(0.75)),
                "iqr": float(
                    feature_data.quantile(0.75) - feature_data.quantile(0.25)
                ),
                "skewness": float(feature_data.skew()),
                "kurtosis": float(feature_data.kurtosis()),
                "null_count": int(reference_data[feature].isnull().sum()),
                "null_percentage": float(
                    reference_data[feature].isnull().sum()
                    / len(reference_data)
                    * 100
                ),
                "unique_values": int(feature_data.nunique()),
                "unique_ratio": float(
                    feature_data.nunique() / len(feature_data)
                ),
            }

            histogram, bin_edges = np.histogram(
                feature_data, bins=bins, density=density
            )
            distribution_stats["histogram"] = histogram.tolist()
            distribution_stats["bin_edges"] = bin_edges.tolist()
            distribution_stats["histogram_bins"] = bins

            reference_distributions[feature] = distribution_stats
            feature_processing_stats["successful"] += 1

            if distribution_stats["null_count"] > 0:
                feature_processing_stats["with_nulls"] += 1
            if distribution_stats["std"] == 0:
                feature_processing_stats["zero_variance"] += 1
            if abs(distribution_stats["skewness"]) > 2:
                feature_processing_stats["high_skew"] += 1

        except Exception as e:
            print(
                f"    Warning: Error processing feature '{feature}': {str(e)}"
            )
            continue

    reference_summary = {
        "total_samples": len(reference_data),
        "total_features": len(feature_names),
        "processed_features": feature_processing_stats["successful"],
        "numerical_features": drift_config["feature_stats"][
            "numerical_features"
        ],
        "categorical_features": drift_config["feature_stats"][
            "categorical_features"
        ],
        "creation_timestamp": pd.Timestamp.now().isoformat(),
        "processing_config": {
            "histogram_bins": bins,
            "density_normalized": density,
            "drift_config_source": drift_config_path,
        },
        "quality_metrics": feature_processing_stats,
        "distributions": reference_distributions,
    }

    print("Persisting reference distributions:")

    joblib.dump(
        reference_summary, "drift_monitoring/reference_distributions.pkl"
    )
    print("  - Distributions saved: reference_distributions.pkl")

    distribution_df = pd.DataFrame(
        {
            "feature": list(reference_distributions.keys()),
            "mean": [
                reference_distributions[f]["mean"]
                for f in reference_distributions.keys()
            ],
            "std": [
                reference_distributions[f]["std"]
                for f in reference_distributions.keys()
            ],
            "min": [
                reference_distributions[f]["min"]
                for f in reference_distributions.keys()
            ],
            "max": [
                reference_distributions[f]["max"]
                for f in reference_distributions.keys()
            ],
            "null_pct": [
                reference_distributions[f]["null_percentage"]
                for f in reference_distributions.keys()
            ],
            "skewness": [
                reference_distributions[f]["skewness"]
                for f in reference_distributions.keys()
            ],
            "kurtosis": [
                reference_distributions[f]["kurtosis"]
                for f in reference_distributions.keys()
            ],
            "unique_ratio": [
                reference_distributions[f]["unique_ratio"]
                for f in reference_distributions.keys()
            ],
        }
    )

    distribution_df.to_csv(
        "drift_monitoring/reference_distributions.csv", index=False
    )
    print("  - Distribution summary saved: reference_distributions.csv")

    top_variable_features = distribution_df.nlargest(5, "std")[
        "feature"
    ].tolist()
    high_skew_features = distribution_df[abs(distribution_df["skewness"]) > 2][
        "feature"
    ].tolist()
    zero_var_features = distribution_df[distribution_df["std"] == 0][
        "feature"
    ].tolist()
    high_null_features = distribution_df[distribution_df["null_pct"] > 10][
        "feature"
    ].tolist()

    print("\nREFERENCE DISTRIBUTIONS SUMMARY")
    print(
        f"Successfully processed: {feature_processing_stats['successful']:,}/{len(feature_names):,} features"
    )
    print(f"Reference samples: {len(reference_data):,}")
    print(f"Most variable features: {', '.join(top_variable_features[:3])}")
    print(f"High skewness features: {len(high_skew_features):,} (|skew| > 2)")
    print(f"Zero variance features: {len(zero_var_features):,}")
    print(f"High missing features: {len(high_null_features):,} (>10% nulls)")
    print(f"Features with nulls: {feature_processing_stats['with_nulls']:,}")
    print("Distribution analysis: COMPLETED")

    return reference_summary


def setup_drift_monitoring_config(
    reference_distributions_path="drift_monitoring/reference_distributions.pkl",
    enable_adaptive_thresholds=True,
    feature_importance_boost=True,
):
    """
    Setup comprehensive drift monitoring configuration with statistical thresholds and alerting rules.
    This function creates a complete monitoring framework including multiple statistical tests,
    adaptive thresholds based on feature characteristics, importance weighting, and multi-tier
    alerting system for production drift detection.
    Args:
        reference_distributions_path (str): Path to reference distributions pickle file
        enable_adaptive_thresholds (bool): Enable dynamic threshold adjustment based on feature stats
        feature_importance_boost (bool): Apply domain-specific importance weighting to features
    Returns:
        dict: Complete drift monitoring configuration containing statistical tests,
              thresholds, alert rules, and monitoring windows
    Raises:
        FileNotFoundError: If reference distributions file doesn't exist
        KeyError: If required distribution statistics are missing
    """
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    print("DRIFT MONITORING CONFIGURATION SETUP")
    print("=" * 50)

    try:
        reference_data = joblib.load(reference_distributions_path)
        print(
            f"Reference distributions loaded: {reference_distributions_path}"
        )
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Reference distributions not found at: {reference_distributions_path}"
        )

    distributions = reference_data["distributions"]
    feature_names = list(distributions.keys())

    print(f"Configuring monitoring for {len(feature_names):,} features")
    print(f"Reference baseline: {reference_data['total_samples']:,} samples")

    monitoring_config = {
        "statistical_tests": {
            "ks_test": {
                "enabled": True,
                "threshold": 0.05,
                "description": "Kolmogorov-Smirnov test for distribution shift detection",
                "sensitivity": "high",
            },
            "wasserstein_distance": {
                "enabled": True,
                "threshold": 0.1,
                "description": "Earth Mover Distance for distribution comparison",
                "sensitivity": "medium",
            },
            "psi_test": {
                "enabled": True,
                "threshold": 0.2,
                "description": "Population Stability Index for stability monitoring",
                "sensitivity": "low",
            },
            "jensen_shannon": {
                "enabled": True,
                "threshold": 0.1,
                "description": "Jensen-Shannon divergence for distribution similarity",
                "sensitivity": "medium",
            },
            "chi_square": {
                "enabled": True,
                "threshold": 0.05,
                "description": "Chi-square test for categorical feature drift",
                "sensitivity": "high",
            },
        },
        "feature_thresholds": {},
        "alert_rules": {
            "critical_drift": {
                "condition": "any_test_fails",
                "threshold_multiplier": 2.0,
                "min_failing_features": 5,
                "min_failing_percentage": 10.0,
                "action": "immediate_alert",
                "severity": "critical",
            },
            "moderate_drift": {
                "condition": "multiple_tests_fail",
                "threshold_multiplier": 1.5,
                "min_failing_features": 10,
                "min_failing_percentage": 20.0,
                "action": "warning_alert",
                "severity": "warning",
            },
            "gradual_drift": {
                "condition": "trend_detection",
                "threshold_multiplier": 1.2,
                "min_failing_features": 15,
                "min_failing_percentage": 30.0,
                "action": "monitoring_alert",
                "severity": "info",
            },
            "data_quality_alert": {
                "null_increase_threshold": 5.0,
                "range_violation_threshold": 0.05,
                "outlier_threshold": 3.0,
                "action": "quality_alert",
                "severity": "warning",
            },
        },
        "monitoring_windows": {
            "real_time": {
                "window_size": 100,
                "check_frequency": "every_batch",
                "retention_days": 1,
            },
            "hourly": {
                "window_size": 1000,
                "check_frequency": "hourly",
                "retention_days": 7,
            },
            "daily": {
                "window_size": 10000,
                "check_frequency": "daily",
                "retention_days": 30,
            },
            "weekly": {
                "window_size": 50000,
                "check_frequency": "weekly",
                "retention_days": 90,
            },
        },
        "feature_importance_weights": {},
        "performance_config": {
            "max_concurrent_tests": 10,
            "batch_processing_size": 1000,
            "memory_limit_mb": 512,
        },
    }

    threshold_stats = {
        "adaptive_features": 0,
        "high_importance_features": 0,
        "custom_thresholds": 0,
    }

    print("Generating feature-specific thresholds:")

    for idx, feature in enumerate(feature_names, 1):
        if idx % 20 == 0 or idx == len(feature_names):
            print(f"  Configuring feature {idx:,}/{len(feature_names):,}")

        dist_stats = distributions[feature]

        if enable_adaptive_thresholds:
            skewness_factor = min(abs(dist_stats["skewness"]), 5) / 10
            std_factor = min(dist_stats["std"], 10) / 20

            dynamic_ks_threshold = np.clip(
                0.05 + skewness_factor * 0.02, 0.03, 0.15
            )
            dynamic_wasserstein = np.clip(0.1 + std_factor * 0.05, 0.05, 0.25)
            dynamic_psi = np.clip(0.2 + skewness_factor * 0.05, 0.1, 0.4)
            dynamic_js = np.clip(
                0.1 + (skewness_factor + std_factor) * 0.02, 0.05, 0.2
            )

            threshold_stats["adaptive_features"] += 1
        else:
            dynamic_ks_threshold = 0.05
            dynamic_wasserstein = 0.1
            dynamic_psi = 0.2
            dynamic_js = 0.1

        monitoring_config["feature_thresholds"][feature] = {
            "ks_test": dynamic_ks_threshold,
            "wasserstein_distance": dynamic_wasserstein,
            "psi_test": dynamic_psi,
            "jensen_shannon": dynamic_js,
            "chi_square": 0.05,
            "range_bounds": {
                "lower": dist_stats["min"]
                - max(dist_stats["std"] * 3, abs(dist_stats["min"]) * 0.1),
                "upper": dist_stats["max"]
                + max(dist_stats["std"] * 3, abs(dist_stats["max"]) * 0.1),
            },
            "null_threshold": min(dist_stats["null_percentage"] + 5.0, 50.0),
            "outlier_threshold": 3.0,
        }

        if feature_importance_boost:
            importance_weight = 1.0

            if any(
                term in feature
                for term in ["EXT_SOURCE", "CREDIT_ACTIVE", "AMT_CREDIT"]
            ):
                importance_weight = 2.5
                threshold_stats["high_importance_features"] += 1
            elif any(
                term in feature
                for term in ["CREDIT", "INCOME", "ANNUITY", "PAYMENT"]
            ):
                importance_weight = 2.0
                threshold_stats["high_importance_features"] += 1
            elif any(
                term in feature for term in ["RATIO", "MEAN", "MAX", "MIN"]
            ):
                importance_weight = 1.5
            elif any(term in feature for term in ["PCA", "BUREAU", "PREV"]):
                importance_weight = 1.3
        else:
            importance_weight = 1.0

        monitoring_config["feature_importance_weights"][feature] = (
            importance_weight
        )

    monitoring_config["metadata"] = {
        "total_features": len(feature_names),
        "reference_samples": reference_data["total_samples"],
        "config_created": pd.Timestamp.now().isoformat(),
        "version": "2.0",
        "model_name": "home_credit_default_risk",
        "adaptive_thresholds_enabled": enable_adaptive_thresholds,
        "feature_importance_enabled": feature_importance_boost,
        "threshold_statistics": threshold_stats,
        "source_distributions": reference_distributions_path,
    }

    print("Persisting monitoring configuration:")

    joblib.dump(monitoring_config, "drift_monitoring/monitoring_config.pkl")
    print("  - Configuration saved: monitoring_config.pkl")

    config_summary = pd.DataFrame(
        {
            "feature": feature_names,
            "ks_threshold": [
                monitoring_config["feature_thresholds"][f]["ks_test"]
                for f in feature_names
            ],
            "wasserstein_threshold": [
                monitoring_config["feature_thresholds"][f][
                    "wasserstein_distance"
                ]
                for f in feature_names
            ],
            "psi_threshold": [
                monitoring_config["feature_thresholds"][f]["psi_test"]
                for f in feature_names
            ],
            "jensen_shannon_threshold": [
                monitoring_config["feature_thresholds"][f]["jensen_shannon"]
                for f in feature_names
            ],
            "importance_weight": [
                monitoring_config["feature_importance_weights"][f]
                for f in feature_names
            ],
            "null_threshold": [
                monitoring_config["feature_thresholds"][f]["null_threshold"]
                for f in feature_names
            ],
        }
    )

    config_summary.to_csv(
        "drift_monitoring/monitoring_thresholds.csv", index=False
    )
    print("  - Threshold summary saved: monitoring_thresholds.csv")

    with open("drift_monitoring/alert_config.json", "w") as f:
        alert_config = {
            "alert_rules": monitoring_config["alert_rules"],
            "monitoring_windows": monitoring_config["monitoring_windows"],
            "statistical_tests": monitoring_config["statistical_tests"],
        }
        json.dump(alert_config, f, indent=2)
    print("  - Alert configuration saved: alert_config.json")

    high_importance_features = config_summary[
        config_summary["importance_weight"] >= 1.5
    ]["feature"].tolist()
    critical_features = config_summary[
        config_summary["importance_weight"] >= 2.0
    ]["feature"].tolist()
    adaptive_threshold_range = config_summary["ks_threshold"].agg(
        ["min", "max", "std"]
    )

    print("\nDRIFT MONITORING CONFIGURATION SUMMARY")
    print(
        f"Statistical tests enabled: {sum(1 for t in monitoring_config['statistical_tests'].values() if t['enabled'])}"
    )
    print(f"Features configured: {len(feature_names):,}")
    print(f"High importance features: {len(high_importance_features):,}")
    print(f"Critical features: {len(critical_features):,}")
    print(f"Adaptive features: {threshold_stats['adaptive_features']:,}")
    print(f"Alert rules configured: {len(monitoring_config['alert_rules']):,}")
    print(
        f"Monitoring windows: {len(monitoring_config['monitoring_windows']):,}"
    )
    print(
        f"Threshold range: KS [{adaptive_threshold_range['min']:.3f}, {adaptive_threshold_range['max']:.3f}]"
    )
    print(f"Configuration version: {monitoring_config['metadata']['version']}")
    print("Monitoring system: READY FOR DEPLOYMENT")

    return monitoring_config

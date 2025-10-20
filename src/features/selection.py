import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import psutil
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.stats import chi2_contingency
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (
    SelectKBest,
    VarianceThreshold,
    chi2,
    f_classif,
    mutual_info_classif,
)
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    cross_val_score,
    train_test_split,
)
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.metrics import AUC
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam


def calculate_predictive_power_top10(
    df, feature_categories, target_col="TARGET"
):
    """
    Calculate predictive power using best practices: Cramér's V for binary,
    Mutual Information for numerical continuous. Return top 10 of each category.
    """

    binary_scores = []
    numerical_scores = []

    print("CALCULATING PREDICTIVE POWER - TOP 10 SELECTION")
    print("=" * 60)

    y = df[target_col]

    print("Processing BINARY features with Cramér's V...")
    if not feature_categories["binary"]:
        print("No BINARY features found - skipping binary analysis")
    else:
        for feature in feature_categories["binary"]:
            contingency_table = pd.crosstab(df[feature], y)
            chi2, _, _, _ = chi2_contingency(contingency_table)
            n = contingency_table.sum().sum()
            cramers_v = np.sqrt(
                chi2 / (n * (min(contingency_table.shape) - 1))
            )
            binary_scores.append({"feature": feature, "score": cramers_v})

    print(
        "Processing NUMERICAL CONTINUOUS features with Mutual Information..."
    )
    X_numerical = df[feature_categories["numerical_continuous"]].fillna(
        df[feature_categories["numerical_continuous"]].median()
    )
    mi_scores = mutual_info_classif(X_numerical, y, random_state=42)

    for feature, score in zip(
        feature_categories["numerical_continuous"], mi_scores
    ):
        numerical_scores.append({"feature": feature, "score": score})

    binary_df = pd.DataFrame(binary_scores).sort_values(
        "score", ascending=False
    )
    numerical_df = pd.DataFrame(numerical_scores).sort_values(
        "score", ascending=False
    )

    top10_binary = binary_df.head(10)["feature"].tolist()
    top10_numerical = numerical_df.head(10)["feature"].tolist()

    if binary_scores:
        print("\nTOP 10 BINARY FEATURES (Cramér's V):")
        print("-" * 40)
        for i, (_, row) in enumerate(binary_df.head(10).iterrows(), 1):
            print(f"{i:2d}. {row['feature']:<25} | Score: {row['score']:.4f}")
    else:
        print("\nNo binary features to rank")

    print("\nTOP 10 NUMERICAL CONTINUOUS (Mutual Information):")
    print("-" * 50)
    for i, (_, row) in enumerate(numerical_df.head(10).iterrows(), 1):
        print(f"{i:2d}. {row['feature']:<25} | Score: {row['score']:.4f}")

    return {
        "top10_binary": top10_binary,
        "top10_numerical": top10_numerical,
        "all_binary_scores": binary_df,
        "all_numerical_scores": numerical_df,
    }


def categorize_features_by_priority(
    train_df, test_df, feature_domains, high_missing_train
):
    """Categorize features by imputation priority using business logic and statistical importance."""

    print("Categorizing Features by Imputation Priority...")
    print("=" * 65)

    start_time = time.time()
    start_memory = psutil.virtual_memory().percent

    priority_categories = {
        "tier_1_business_logic": [],
        "tier_2_statistical_simple": [],
        "tier_3_predictive_advanced": [],
        "tier_4_strategic_preserve": [],
    }

    business_logic_patterns = {
        "zero_impute": [
            "_COUNT",
            "_SUM",
            "_MAX",
            "_MIN",
            "_MEAN",
            "AMT_",
            "CNT_",
            "DAYS_",
        ],
        "mode_impute": ["NAME_", "CODE_", "FLAG_", "_TYPE"],
        "preserve_nan": ["_MISSING", "_FLAG", "RISK_", "_RATIO"],
    }

    high_missing_dict = {feat[0]: feat[1] for feat in high_missing_train}

    target_correlations = {}

    print("Computing target correlations for feature ranking...")

    numeric_cols = train_df.select_dtypes(include=[np.number]).columns
    numeric_cols = [
        col
        for col in numeric_cols
        if col in train_df.columns and "TARGET" not in col
    ]

    for col in numeric_cols[:200]:
        try:
            if train_df[col].notna().sum() > 1000:
                corr = train_df[col].corr(train_df["SK_ID_CURR"])
                target_correlations[col] = (
                    abs(corr) if not pd.isna(corr) else 0
                )
        except (ValueError, TypeError, KeyError):
            target_correlations[col] = 0

    sorted_by_importance = sorted(
        target_correlations.items(), key=lambda x: x[1], reverse=True
    )
    high_importance_features = set(
        [feat[0] for feat in sorted_by_importance[:50]]
    )

    processed_features = 0
    domain_stats = {}

    for domain, features in feature_domains.items():
        if not features:
            continue

        domain_stats[domain] = {
            "tier_1": 0,
            "tier_2": 0,
            "tier_3": 0,
            "tier_4": 0,
        }

        print(
            f"Processing {domain.upper()} domain ({len(features)} features)..."
        )

        for feature in features:
            missing_pct_train = high_missing_dict.get(feature, 0)
            is_high_importance = feature in high_importance_features

            categorized = False

            for pattern_type, patterns in business_logic_patterns.items():
                if any(pattern in feature.upper() for pattern in patterns):
                    if (
                        pattern_type == "zero_impute"
                        and missing_pct_train < 90
                    ):
                        priority_categories["tier_1_business_logic"].append(
                            {
                                "feature": feature,
                                "domain": domain,
                                "missing_pct": missing_pct_train,
                                "strategy": "zero_fill",
                                "importance": target_correlations.get(
                                    feature, 0
                                ),
                            }
                        )
                        domain_stats[domain]["tier_1"] += 1
                        categorized = True
                        break

                    elif (
                        pattern_type == "mode_impute"
                        and missing_pct_train < 80
                    ):
                        priority_categories[
                            "tier_2_statistical_simple"
                        ].append(
                            {
                                "feature": feature,
                                "domain": domain,
                                "missing_pct": missing_pct_train,
                                "strategy": "mode_fill",
                                "importance": target_correlations.get(
                                    feature, 0
                                ),
                            }
                        )
                        domain_stats[domain]["tier_2"] += 1
                        categorized = True
                        break

                    elif pattern_type == "preserve_nan":
                        priority_categories[
                            "tier_4_strategic_preserve"
                        ].append(
                            {
                                "feature": feature,
                                "domain": domain,
                                "missing_pct": missing_pct_train,
                                "strategy": "preserve_nan",
                                "importance": target_correlations.get(
                                    feature, 0
                                ),
                            }
                        )
                        domain_stats[domain]["tier_4"] += 1
                        categorized = True
                        break

            if not categorized:
                if missing_pct_train > 95:
                    priority_categories["tier_4_strategic_preserve"].append(
                        {
                            "feature": feature,
                            "domain": domain,
                            "missing_pct": missing_pct_train,
                            "strategy": "drop_candidate",
                            "importance": target_correlations.get(feature, 0),
                        }
                    )
                    domain_stats[domain]["tier_4"] += 1

                elif is_high_importance or missing_pct_train < 30:
                    priority_categories["tier_3_predictive_advanced"].append(
                        {
                            "feature": feature,
                            "domain": domain,
                            "missing_pct": missing_pct_train,
                            "strategy": "iterative_impute",
                            "importance": target_correlations.get(feature, 0),
                        }
                    )
                    domain_stats[domain]["tier_3"] += 1

                else:
                    if train_df[feature].dtype in [
                        "float64",
                        "float32",
                        "int64",
                        "int32",
                    ]:
                        strategy = "median_fill"
                    else:
                        strategy = "mode_fill"

                    priority_categories["tier_2_statistical_simple"].append(
                        {
                            "feature": feature,
                            "domain": domain,
                            "missing_pct": missing_pct_train,
                            "strategy": strategy,
                            "importance": target_correlations.get(feature, 0),
                        }
                    )
                    domain_stats[domain]["tier_2"] += 1

            processed_features += 1

    current_memory = psutil.virtual_memory().percent
    categorization_time = time.time() - start_time

    print("Domain Distribution:")
    for domain, stats in domain_stats.items():
        total_domain = sum(stats.values())
        print(
            f"  {domain.upper()}: T1={stats['tier_1']} | T2={stats['tier_2']} | T3={stats['tier_3']} | T4={stats['tier_4']} | Total={total_domain}"
        )

    total_by_tier = {
        tier: len(features) for tier, features in priority_categories.items()
    }

    print("=" * 65)
    print("PRIORITIZATION SUMMARY:")
    print(
        f"Tier 1 (Business Logic): {total_by_tier['tier_1_business_logic']} features"
    )
    print(
        f"Tier 2 (Statistical Simple): {total_by_tier['tier_2_statistical_simple']} features"
    )
    print(
        f"Tier 3 (Predictive Advanced): {total_by_tier['tier_3_predictive_advanced']} features"
    )
    print(
        f"Tier 4 (Strategic Preserve): {total_by_tier['tier_4_strategic_preserve']} features"
    )
    print(f"Total Features Processed: {processed_features}")
    print(
        f"Memory Usage: {start_memory:.1f}% -> {current_memory:.1f}% | Time: {categorization_time:.2f}s"
    )
    print("Feature Prioritization: COMPLETED")

    return priority_categories, domain_stats, target_correlations


def analyze_feature_correlations(
    train_df, correlation_threshold=0.95, sample_size=50000
):
    """Advanced correlation analysis to identify highly correlated feature groups for removal."""

    print("Advanced Correlation Analysis Pipeline")
    print("=" * 50)

    start_time = time.time()
    features = [col for col in train_df.columns if col != "TARGET"]
    n_features = len(features)

    if len(train_df) > sample_size:
        sample_df = train_df[features].sample(n=sample_size, random_state=42)
        print(f"Sampling {sample_size:,} rows for correlation analysis...")
    else:
        sample_df = train_df[features]
        print(f"Using all {len(train_df):,} rows for correlation analysis...")

    print(f"Computing correlation matrix for {n_features:,} features...")

    numeric_features = sample_df.select_dtypes(
        include=[np.number]
    ).columns.tolist()
    corr_matrix = sample_df[numeric_features].corr().abs()

    upper_triangle = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    high_corr_pairs = []
    correlation_groups = {}
    features_to_remove = set()

    print(
        f"Identifying feature pairs with correlation > {correlation_threshold}..."
    )

    existing_features = set(corr_matrix.columns)

    for column in upper_triangle.columns:
        if column not in existing_features:
            continue

        high_corr_mask = upper_triangle[column] > correlation_threshold
        correlated_features = upper_triangle.index[high_corr_mask].tolist()
        correlated_features = [
            f for f in correlated_features if f in existing_features
        ]

        if correlated_features:
            for corr_feature in correlated_features:
                if (
                    corr_feature in existing_features
                    and column in existing_features
                ):
                    corr_value = upper_triangle.loc[corr_feature, column]
                    high_corr_pairs.append((column, corr_feature, corr_value))

                    group_found = False
                    for group_key, members in correlation_groups.items():
                        if column in members or corr_feature in members:
                            if column not in members:
                                members.append(column)
                            if corr_feature not in members:
                                members.append(corr_feature)
                                features_to_remove.add(corr_feature)
                            group_found = True
                            break

                    if not group_found:
                        group_key = f"group_{len(correlation_groups)}"
                        correlation_groups[group_key] = [column, corr_feature]
                        features_to_remove.add(corr_feature)

    correlation_stats = {
        "mean_correlation": corr_matrix.values[
            np.triu_indices_from(corr_matrix, k=1)
        ].mean(),
        "max_correlation": corr_matrix.values[
            np.triu_indices_from(corr_matrix, k=1)
        ].max(),
        "high_corr_pairs": len(high_corr_pairs),
        "correlation_groups": len(correlation_groups),
        "features_to_remove": len(features_to_remove),
    }

    analysis_time = time.time() - start_time

    print("Correlation Analysis Results:")
    print(f"  Numeric Features Analyzed: {len(numeric_features):,}")
    print(f"  Mean Correlation: {correlation_stats['mean_correlation']:.4f}")
    print(f"  Max Correlation: {correlation_stats['max_correlation']:.4f}")
    print(
        f"  High Correlation Pairs: {correlation_stats['high_corr_pairs']:,}"
    )
    print(f"  Correlation Groups: {correlation_stats['correlation_groups']:,}")
    print(
        f"  Features for Removal: {correlation_stats['features_to_remove']:,}"
    )
    print(f"  Analysis Time: {analysis_time:.2f}s")
    print("=" * 50)
    print("Correlation Analysis: COMPLETED")

    return {
        "correlation_matrix": corr_matrix,
        "high_corr_pairs": high_corr_pairs,
        "correlation_groups": correlation_groups,
        "features_to_remove": list(features_to_remove),
        "correlation_stats": correlation_stats,
        "numeric_features": numeric_features,
    }


def remove_correlated_features(train_df, test_df, correlation_results):
    """Remove highly correlated features from both datasets."""

    print("Correlated Features Removal Pipeline")
    print("=" * 45)

    start_time = time.time()
    features_to_remove = correlation_results["features_to_remove"]

    print(
        f"Removing {len(features_to_remove):,} highly correlated features..."
    )

    train_uncorr = train_df.drop(columns=features_to_remove, errors="ignore")
    test_uncorr = test_df.drop(columns=features_to_remove, errors="ignore")

    original_features = train_df.shape[1] - 1
    remaining_features = train_uncorr.shape[1] - 1

    removal_time = time.time() - start_time

    print("Removal Results:")
    print(f"  Original Features: {original_features:,}")
    print(f"  Features Removed: {len(features_to_remove):,}")
    print(f"  Remaining Features: {remaining_features:,}")
    print(
        f"  Reduction Rate: {len(features_to_remove) / original_features:.1%}"
    )
    print(f"  Train Shape: {train_uncorr.shape}")
    print(f"  Test Shape: {test_uncorr.shape}")
    print(f"  Removal Time: {removal_time:.2f}s")
    print("=" * 45)
    print("Correlation Removal: COMPLETED")

    return train_uncorr, test_uncorr


def univariate_feature_selection(train_df, sample_size=100000, k_best=500):
    """Advanced univariate feature selection using multiple statistical tests."""

    print("Univariate Feature Selection Pipeline")
    print("=" * 50)

    start_time = time.time()
    features = [col for col in train_df.columns if col != "TARGET"]
    target = train_df["TARGET"]

    if len(train_df) > sample_size:
        sample_indices = np.random.choice(
            len(train_df), sample_size, replace=False
        )
        X_sample = train_df[features].iloc[sample_indices]
        y_sample = target.iloc[sample_indices]
        print(f"Using sample of {sample_size:,} rows for selection...")
    else:
        X_sample = train_df[features]
        y_sample = target
        print(f"Using all {len(train_df):,} rows for selection...")

    print(f"Analyzing {len(features):,} features with univariate tests...")

    feature_scores = pd.DataFrame({"feature": features})

    print("Computing F-statistic scores...")
    f_selector = SelectKBest(score_func=f_classif, k="all")
    f_selector.fit(X_sample, y_sample)
    feature_scores["f_score"] = f_selector.scores_
    feature_scores["f_pvalue"] = f_selector.pvalues_

    print("Computing mutual information scores...")
    mi_scores = mutual_info_classif(
        X_sample, y_sample, random_state=42, n_neighbors=3
    )
    feature_scores["mi_score"] = mi_scores

    X_positive = MinMaxScaler().fit_transform(X_sample)
    print("Computing Chi-square scores...")
    chi2_selector = SelectKBest(score_func=chi2, k="all")
    chi2_selector.fit(X_positive, y_sample)
    feature_scores["chi2_score"] = chi2_selector.scores_
    feature_scores["chi2_pvalue"] = chi2_selector.pvalues_

    feature_scores["f_rank"] = feature_scores["f_score"].rank(ascending=False)
    feature_scores["mi_rank"] = feature_scores["mi_score"].rank(
        ascending=False
    )
    feature_scores["chi2_rank"] = feature_scores["chi2_score"].rank(
        ascending=False
    )

    feature_scores["combined_rank"] = (
        feature_scores["f_rank"]
        + feature_scores["mi_rank"]
        + feature_scores["chi2_rank"]
    ) / 3

    feature_scores = feature_scores.sort_values("combined_rank")

    selected_features = feature_scores.head(k_best)["feature"].tolist()

    selection_time = time.time() - start_time

    print("Selection Results:")
    print(f"  Features Analyzed: {len(features):,}")
    print(f"  Features Selected: {len(selected_features):,}")
    print(f"  Selection Rate: {len(selected_features) / len(features):.1%}")

    print("\nTop 5 Features by Combined Ranking:")
    for i, row in feature_scores.head(5).iterrows():
        print(f"  {row['feature'][:30]:<30} Rank: {row['combined_rank']:.1f}")

    print("\nScore Statistics:")
    print(f"  F-Score Mean: {feature_scores['f_score'].mean():.2f}")
    print(f"  MI-Score Mean: {feature_scores['mi_score'].mean():.4f}")
    print(f"  Chi2-Score Mean: {feature_scores['chi2_score'].mean():.2f}")

    print(f"  Selection Time: {selection_time:.2f}s")
    print("=" * 50)
    print("Univariate Selection: COMPLETED")

    return {
        "selected_features": selected_features,
        "feature_scores": feature_scores,
        "selection_stats": {
            "original_count": len(features),
            "selected_count": len(selected_features),
            "selection_rate": len(selected_features) / len(features),
        },
    }


def apply_univariate_selection(train_df, test_df, univariate_results):
    """Apply univariate feature selection to both datasets."""

    print("Applying Univariate Selection")
    print("=" * 35)

    start_time = time.time()
    selected_features = univariate_results["selected_features"]

    train_selected = train_df[["TARGET"] + selected_features].copy()
    test_selected = test_df[selected_features].copy()

    apply_time = time.time() - start_time

    print("Selection Applied:")
    print(f"  Train Shape: {train_selected.shape}")
    print(f"  Test Shape: {test_selected.shape}")
    print(f"  Features: {len(selected_features):,}")
    print(f"  Apply Time: {apply_time:.2f}s")
    print("=" * 35)
    print("Selection: APPLIED")

    return train_selected, test_selected


def model_based_feature_selection(
    train_df, n_estimators=100, max_features=300, sample_size=50000
):
    """Model-based feature selection using LightGBM feature importance."""

    print("Model-Based Feature Selection Pipeline")
    print("=" * 50)

    start_time = time.time()
    features = [col for col in train_df.columns if col != "TARGET"]

    if len(train_df) > sample_size:
        sample_df = train_df.sample(n=sample_size, random_state=42)
        print(f"Using sample of {sample_size:,} rows for model training...")
    else:
        sample_df = train_df
        print(f"Using all {len(train_df):,} rows for model training...")

    print("Cleaning feature names for LightGBM compatibility...")
    feature_name_mapping = {}
    clean_features = []
    used_names = set()

    for i, feature in enumerate(features):
        clean_name = "".join(c if c.isalnum() else "_" for c in feature)
        clean_name = re.sub(r"_{2,}", "_", clean_name)
        clean_name = clean_name.strip("_")

        if not clean_name or clean_name in used_names:
            clean_name = f"feature_{i}"

        while clean_name in used_names:
            clean_name = f"{clean_name}_{len(used_names)}"

        used_names.add(clean_name)
        feature_name_mapping[feature] = clean_name
        clean_features.append(clean_name)

    X_sample = sample_df[features].copy()
    X_sample.columns = clean_features
    y_sample = sample_df["TARGET"]

    print(f"Training LightGBM on {len(features):,} cleaned features...")

    X_train, X_val, y_train, y_val = train_test_split(
        X_sample, y_sample, test_size=0.2, stratify=y_sample, random_state=42
    )

    lgb_params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.1,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "random_state": 42,
    }

    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    model = lgb.train(
        lgb_params,
        train_data,
        valid_sets=[val_data],
        num_boost_round=n_estimators,
        callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)],
    )

    feature_importance = pd.DataFrame(
        {
            "feature": features,
            "clean_feature": clean_features,
            "importance": model.feature_importance(importance_type="gain"),
            "split_importance": model.feature_importance(
                importance_type="split"
            ),
        }
    )

    feature_importance["importance_rank"] = feature_importance[
        "importance"
    ].rank(ascending=False)
    feature_importance["split_rank"] = feature_importance[
        "split_importance"
    ].rank(ascending=False)
    feature_importance["combined_rank"] = (
        feature_importance["importance_rank"]
        + feature_importance["split_rank"]
    ) / 2

    feature_importance = feature_importance.sort_values("combined_rank")

    selected_features = feature_importance.head(max_features)[
        "feature"
    ].tolist()

    selection_time = time.time() - start_time

    print("Model Selection Results:")
    print(f"  Features Analyzed: {len(features):,}")
    print(f"  Features Selected: {len(selected_features):,}")
    print(f"  Selection Rate: {len(selected_features) / len(features):.1%}")
    print(f"  Model AUC: {model.best_score['valid_0']['auc']:.4f}")

    print("\nTop 5 Features by Importance:")
    for i, row in feature_importance.head(5).iterrows():
        print(f"  {row['feature'][:30]:<30} Gain: {row['importance']:.0f}")

    print(f"  Selection Time: {selection_time:.2f}s")
    print("=" * 50)
    print("Model-Based Selection: COMPLETED")

    return {
        "selected_features": selected_features,
        "feature_importance": feature_importance,
        "model": model,
        "model_score": model.best_score["valid_0"]["auc"],
    }


def apply_final_selection(train_df, test_df, model_results):
    """Apply final model-based feature selection to both datasets."""

    print("Final Feature Selection Application")
    print("=" * 40)

    start_time = time.time()
    selected_features = model_results["selected_features"]

    train_final = train_df[["TARGET"] + selected_features].copy()
    test_final = test_df[selected_features].copy()

    apply_time = time.time() - start_time

    print("Final Selection Applied:")
    print(f"  Train Shape: {train_final.shape}")
    print(f"  Test Shape: {test_final.shape}")
    print(f"  Final Features: {len(selected_features):,}")
    print(f"  Apply Time: {apply_time:.2f}s")
    print("=" * 40)
    print("Final Selection: APPLIED")

    return train_final, test_final


def create_feature_selection_summary(
    original_features,
    final_features,
    cleanup_results,
    correlation_analysis,
    univariate_results,
    model_results,
):
    """Create comprehensive summary of feature selection process."""

    print("Advanced Feature Selection Summary")
    print("=" * 60)

    pipeline_stages = {
        "Original Features": original_features,
        "After Quality Cleanup": original_features
        - len(cleanup_results["removed_features"]),
        "After Correlation Removal": original_features
        - len(cleanup_results["removed_features"])
        - len(correlation_analysis["features_to_remove"]),
        "After Univariate Selection": len(
            univariate_results["selected_features"]
        ),
        "Final Model Selection": len(model_results["selected_features"]),
    }

    print("Feature Selection Pipeline:")
    prev_count = original_features
    for stage, count in pipeline_stages.items():
        reduction = prev_count - count if prev_count != count else 0
        reduction_pct = (reduction / prev_count * 100) if prev_count > 0 else 0
        print(f"  {stage:<25} {count:>6,} ({reduction_pct:>5.1f}% reduction)")
        prev_count = count

    total_reduction = original_features - final_features
    total_reduction_pct = total_reduction / original_features * 100

    print("\nOverall Results:")
    print(f"  Original Features: {original_features:,}")
    print(f"  Final Features: {final_features:,}")
    print(
        f"  Total Reduction: {total_reduction:,} ({total_reduction_pct:.1f}%)"
    )
    print(f"  Retention Rate: {final_features / original_features:.1%}")

    print("\nRemoval Breakdown:")
    print(f"  Quality Issues: {len(cleanup_results['removed_features']):,}")
    print(
        f"  High Correlation: {len(correlation_analysis['features_to_remove']):,}"
    )
    print(
        f"  Univariate Filter: {869 - len(univariate_results['selected_features']):,}"
    )
    print(
        f"  Model-Based Filter: {len(univariate_results['selected_features']) - len(model_results['selected_features']):,}"
    )

    print("\nFinal Model Performance:")
    print(f"  Validation AUC: {model_results['model_score']:.4f}")

    print("\nTop 10 Selected Features:")
    for i, row in model_results["feature_importance"].head(10).iterrows():
        importance = row["importance"]
        feature = row["feature"][:35]
        print(f"  {i + 1:2}. {feature:<35} {importance:>8.0f}")

    print("=" * 60)
    print("ADVANCED FEATURE SELECTION: COMPLETED")

    return {
        "pipeline_stages": pipeline_stages,
        "total_reduction": total_reduction,
        "retention_rate": final_features / original_features,
        "final_auc": model_results["model_score"],
    }


def apply_variance_threshold(
    train_df,
    test_df,
    variance_threshold=0.01,
    correlation_threshold=0.95,
    sample_size=10000,
    n_estimators=50,
    random_state=42,
):
    """Remove low-variance and highly correlated features to improve signal-to-noise ratio."""

    print("Applying Variance Threshold and Noise Reduction...")
    print("=" * 50)

    start_time = time.time()

    X_train = train_df.drop("TARGET", axis=1)
    y_train = train_df["TARGET"]

    initial_features = len(X_train.columns)
    print(f"Initial Features: {initial_features:,}")

    print("Step 1: Removing zero-variance features...")
    zero_var_features = X_train.columns[X_train.var() == 0].tolist()
    X_train = X_train.drop(columns=zero_var_features)
    print(f"  Removed {len(zero_var_features)} zero-variance features")

    print("Step 2: Applying variance threshold...")
    var_selector = VarianceThreshold(threshold=variance_threshold)
    X_train_var = pd.DataFrame(
        var_selector.fit_transform(X_train),
        columns=X_train.columns[var_selector.get_support()],
        index=X_train.index,
    )
    low_var_removed = (
        initial_features - len(zero_var_features) - len(X_train_var.columns)
    )
    print(
        f"  Removed {low_var_removed} low-variance features (threshold: {variance_threshold})"
    )

    print("Step 3: Removing highly correlated features...")
    correlation_matrix = X_train_var.corr().abs()
    upper_triangle = correlation_matrix.where(
        np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
    )

    highly_corr_features = [
        column
        for column in upper_triangle.columns
        if any(upper_triangle[column] > correlation_threshold)
    ]

    X_train_final = X_train_var.drop(columns=highly_corr_features)
    print(
        f"  Removed {len(highly_corr_features)} highly correlated features (threshold: {correlation_threshold})"
    )

    print("Step 4: Applying to test set...")
    X_test = test_df[X_train_final.columns]

    print("Step 5: Noise detection via feature stability...")
    feature_stability = {}
    sample_size_final = min(sample_size, len(X_train_final))

    for i in range(3):
        sample_idx = np.random.choice(
            len(X_train_final), sample_size_final, replace=False
        )
        X_sample = X_train_final.iloc[sample_idx]
        y_sample = y_train.iloc[sample_idx]

        rf_model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state + i, n_jobs=-1
        )
        rf_model.fit(X_sample, y_sample)

        for j, feature in enumerate(X_train_final.columns):
            if feature not in feature_stability:
                feature_stability[feature] = []
            feature_stability[feature].append(rf_model.feature_importances_[j])

    stability_scores = {
        feature: np.std(scores) / (np.mean(scores) + 1e-8)
        for feature, scores in feature_stability.items()
    }

    stable_features = [
        feature
        for feature, score in stability_scores.items()
        if score < np.percentile(list(stability_scores.values()), 90)
    ]

    X_train_stable = X_train_final[stable_features]
    X_test_stable = X_test[stable_features]

    unstable_removed = len(X_train_final.columns) - len(stable_features)
    print(f"  Removed {unstable_removed} unstable features (top 10% noise)")

    train_filtered = pd.concat([X_train_stable, y_train], axis=1)
    test_filtered = X_test_stable.copy()

    reduction_time = time.time() - start_time
    total_removed = initial_features - len(stable_features)

    print("=" * 50)
    print("Feature Reduction Summary:")
    print(f"  Initial: {initial_features:,} → Final: {len(stable_features):,}")
    print(
        f"  Removed: {total_removed:,} ({total_removed / initial_features:.1%})"
    )
    print(
        f"  Memory Reduction: {(X_train.memory_usage(deep=True).sum() - X_train_stable.memory_usage(deep=True).sum()) / 1024**2:.1f}MB"
    )
    print(f"  Processing Time: {reduction_time:.2f}s")
    print("Variance Filtering: COMPLETED")

    return {
        "train_filtered": train_filtered,
        "test_filtered": test_filtered,
        "selected_features": stable_features,
        "removed_features": {
            "zero_variance": zero_var_features,
            "low_variance": low_var_removed,
            "high_correlation": highly_corr_features,
            "unstable": unstable_removed,
        },
    }


def rank_features_multi_algorithm(
    train_df,
    sample_size=30000,
    n_estimators=200,
    max_depth=15,
    n_trials=30,
    top_features=200,
    cv_folds=3,
    random_state=42,
):
    """Rank features using multiple algorithms with Optuna-optimized ensemble weighting."""

    print("Multi-Algorithm Feature Ranking Pipeline...")
    print("=" * 50)

    start_time = time.time()

    X_train = train_df.drop("TARGET", axis=1)
    y_train = train_df["TARGET"]

    original_features = X_train.columns.tolist()
    print(
        f"Ranking {len(original_features):,} features across 4 algorithms..."
    )

    print("Cleaning feature names for algorithm compatibility...")
    feature_name_mapping = {}
    clean_features = []
    used_names = set()

    for i, feature in enumerate(original_features):
        clean_name = "".join(c if c.isalnum() else "_" for c in str(feature))
        clean_name = re.sub(r"_{2,}", "_", clean_name)
        clean_name = clean_name.strip("_")

        if not clean_name or clean_name in used_names:
            clean_name = f"feature_{i}"

        while clean_name in used_names:
            clean_name = f"{clean_name}_{len(used_names)}"

        used_names.add(clean_name)
        feature_name_mapping[feature] = clean_name
        clean_features.append(clean_name)

    X_train_clean = X_train.copy()
    X_train_clean.columns = clean_features

    sample_size_final = min(sample_size, len(X_train_clean))
    sample_idx = np.random.choice(
        len(X_train_clean), sample_size_final, replace=False
    )
    X_sample = X_train_clean.iloc[sample_idx]
    y_sample = y_train.iloc[sample_idx]

    print("Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        max_depth=max_depth,
    )
    rf_model.fit(X_sample, y_sample)
    rf_importance = rf_model.feature_importances_

    print("Training XGBoost...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        eval_metric="logloss",
        verbosity=0,
    )
    xgb_model.fit(X_sample, y_sample)
    xgb_importance = xgb_model.feature_importances_

    print("Training LightGBM...")
    lgb_model = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_model.fit(X_sample, y_sample)
    lgb_importance = lgb_model.feature_importances_

    print("Training CatBoost...")
    cat_model = CatBoostClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        thread_count=-1,
        verbose=False,
    )
    cat_model.fit(X_sample, y_sample)
    cat_importance = cat_model.feature_importances_

    feature_rankings = pd.DataFrame(
        {
            "original_feature": original_features,
            "clean_feature": clean_features,
            "rf_importance": rf_importance,
            "xgb_importance": xgb_importance,
            "lgb_importance": lgb_importance,
            "cat_importance": cat_importance,
        }
    )

    for col in [
        "rf_importance",
        "xgb_importance",
        "lgb_importance",
        "cat_importance",
    ]:
        feature_rankings[f"{col}_rank"] = feature_rankings[col].rank(
            ascending=False
        )
        feature_rankings[f"{col}_norm"] = (
            feature_rankings[col] / feature_rankings[col].max()
        )

    def objective(trial):
        rf_weight = trial.suggest_float("rf_weight", 0.1, 0.4)
        xgb_weight = trial.suggest_float("xgb_weight", 0.1, 0.4)
        lgb_weight = trial.suggest_float("lgb_weight", 0.1, 0.4)
        cat_weight = 1.0 - rf_weight - xgb_weight - lgb_weight

        if cat_weight < 0.1 or cat_weight > 0.4:
            return 0.0

        ensemble_score = (
            rf_weight * feature_rankings["rf_importance_norm"]
            + xgb_weight * feature_rankings["xgb_importance_norm"]
            + lgb_weight * feature_rankings["lgb_importance_norm"]
            + cat_weight * feature_rankings["cat_importance_norm"]
        )

        top_indices = ensemble_score.nlargest(top_features).index
        top_clean_features = feature_rankings.loc[
            top_indices, "clean_feature"
        ].tolist()

        X_top = X_sample[top_clean_features]

        cv_scores = cross_val_score(
            lgb.LGBMClassifier(
                n_estimators=50, random_state=random_state, verbose=-1
            ),
            X_top,
            y_sample,
            cv=cv_folds,
            scoring="roc_auc",
            n_jobs=-1,
        )

        return cv_scores.mean()

    print("Optimizing ensemble weights...")
    study = optuna.create_study(direction="maximize")
    study.optimize(
        objective, n_trials=n_trials, n_jobs=-1, show_progress_bar=False
    )

    best_weights = study.best_params
    cat_weight = 1.0 - sum(
        [
            best_weights[key]
            for key in best_weights.keys()
            if key != "cat_weight"
        ]
    )
    best_weights["cat_weight"] = cat_weight

    feature_rankings["ensemble_score"] = (
        best_weights["rf_weight"] * feature_rankings["rf_importance_norm"]
        + best_weights["xgb_weight"] * feature_rankings["xgb_importance_norm"]
        + best_weights["lgb_weight"] * feature_rankings["lgb_importance_norm"]
        + best_weights["cat_weight"] * feature_rankings["cat_importance_norm"]
    )

    feature_rankings["ensemble_rank"] = feature_rankings[
        "ensemble_score"
    ].rank(ascending=False)
    feature_rankings = feature_rankings.sort_values("ensemble_rank")

    ranking_time = time.time() - start_time

    print("=" * 50)
    print("Algorithm Performance Summary:")
    print(
        f"  Random Forest AUC: {cross_val_score(rf_model, X_sample, y_sample, cv=cv_folds, scoring='roc_auc', n_jobs=-1).mean():.4f}"
    )
    print(
        f"  XGBoost AUC: {cross_val_score(xgb_model, X_sample, y_sample, cv=cv_folds, scoring='roc_auc', n_jobs=-1).mean():.4f}"
    )
    print(
        f"  LightGBM AUC: {cross_val_score(lgb_model, X_sample, y_sample, cv=cv_folds, scoring='roc_auc', n_jobs=-1).mean():.4f}"
    )
    print(
        f"  CatBoost AUC: {cross_val_score(cat_model, X_sample, y_sample, cv=cv_folds, scoring='roc_auc', n_jobs=-1).mean():.4f}"
    )

    print("\nOptimal Ensemble Weights:")
    for algo, weight in best_weights.items():
        print(f"  {algo.replace('_weight', '').upper()}: {weight:.3f}")

    print("\nTop 5 Features by Ensemble Score:")
    for i, row in feature_rankings.head(5).iterrows():
        print(
            f"  {row['original_feature'][:35]:<35} Score: {row['ensemble_score']:.4f}"
        )

    print(f"\nEnsemble AUC: {study.best_value:.4f}")
    print(f"Ranking Time: {ranking_time:.2f}s")
    print("Multi-Algorithm Ranking: COMPLETED")

    return {
        "feature_rankings": feature_rankings,
        "feature_name_mapping": feature_name_mapping,
        "best_weights": best_weights,
        "ensemble_score": study.best_value,
        "models": {
            "rf": rf_model,
            "xgb": xgb_model,
            "lgb": lgb_model,
            "cat": cat_model,
        },
    }


def select_permutation_important(
    train_df,
    test_df,
    feature_rankings_data,
    top_n_features=300,
    sample_size=20000,
    val_size=5000,
    n_estimators=150,
    max_depth=8,
    n_permutations=5,
    n_trials=25,
    random_state=42,
):
    """Use permutation importance to identify features critical for model performance."""

    print("Permutation Importance Analysis...")
    print("=" * 50)

    start_time = time.time()

    X_train = train_df.drop("TARGET", axis=1)
    y_train = train_df["TARGET"]

    original_features = X_train.columns.tolist()
    feature_name_mapping = feature_rankings_data["feature_name_mapping"]

    X_train_clean = X_train.copy()
    X_train_clean.columns = [
        feature_name_mapping[col] for col in X_train.columns
    ]

    print(
        f"Analyzing {len(original_features):,} features with permutation importance..."
    )

    sample_size_final = min(sample_size, len(X_train_clean))
    sample_idx = np.random.choice(
        len(X_train_clean), sample_size_final, replace=False
    )
    X_sample = X_train_clean.iloc[sample_idx]
    y_sample = y_train.iloc[sample_idx]

    top_features_from_ranking = (
        feature_rankings_data["feature_rankings"]
        .head(top_n_features)["original_feature"]
        .tolist()
    )
    top_clean_features = [
        feature_name_mapping[feat] for feat in top_features_from_ranking
    ]

    X_top = X_sample[top_clean_features]

    print("Training baseline model for permutation analysis...")
    baseline_model = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
        max_depth=max_depth,
    )
    baseline_model.fit(X_top, y_sample)

    X_val_sample_size = min(val_size, len(X_train_clean) - sample_size_final)
    remaining_idx = np.setdiff1d(np.arange(len(X_train_clean)), sample_idx)
    val_idx = np.random.choice(remaining_idx, X_val_sample_size, replace=False)
    X_val = X_train_clean.iloc[val_idx][top_clean_features]
    y_val = y_train.iloc[val_idx]

    print("Computing permutation importance (parallel processing)...")

    def compute_permutation_score(feature_idx):
        feature = top_clean_features[feature_idx]
        X_val_permuted = X_val.copy()

        baseline_score = roc_auc_score(
            y_val, baseline_model.predict_proba(X_val)[:, 1]
        )

        permutation_scores = []
        for _ in range(n_permutations):
            X_val_permuted[feature] = np.random.permutation(
                X_val_permuted[feature].values
            )
            permuted_score = roc_auc_score(
                y_val, baseline_model.predict_proba(X_val_permuted)[:, 1]
            )
            permutation_scores.append(baseline_score - permuted_score)
            X_val_permuted[feature] = X_val[feature]

        return {
            "feature": feature,
            "original_feature": top_features_from_ranking[feature_idx],
            "importance_mean": np.mean(permutation_scores),
            "importance_std": np.std(permutation_scores),
        }

    with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
        permutation_results = list(
            executor.map(
                compute_permutation_score, range(len(top_clean_features))
            )
        )

    permutation_df = pd.DataFrame(permutation_results)
    permutation_df["importance_rank"] = permutation_df["importance_mean"].rank(
        ascending=False
    )
    permutation_df = permutation_df.sort_values("importance_rank")

    def objective(trial):
        importance_threshold = trial.suggest_float(
            "importance_threshold", 0.0001, 0.01, log=True
        )
        stability_threshold = trial.suggest_float(
            "stability_threshold", 0.5, 2.0
        )

        selected_features = permutation_df[
            (permutation_df["importance_mean"] > importance_threshold)
            & (
                permutation_df["importance_std"]
                < stability_threshold * permutation_df["importance_mean"]
            )
        ]["feature"].tolist()

        if len(selected_features) < 50 or len(selected_features) > 250:
            return 0.0

        X_selected = X_sample[selected_features]

        cv_scores = cross_val_score(
            lgb.LGBMClassifier(
                n_estimators=100, random_state=random_state, verbose=-1
            ),
            X_selected,
            y_sample,
            cv=3,
            scoring="roc_auc",
            n_jobs=-1,
        )

        feature_efficiency = cv_scores.mean() * (
            len(selected_features) / len(top_clean_features)
        )

        return feature_efficiency

    print("Optimizing permutation importance thresholds...")
    study = optuna.create_study(direction="maximize")
    study.optimize(
        objective, n_trials=n_trials, n_jobs=-1, show_progress_bar=False
    )

    best_params = study.best_params

    final_features = permutation_df[
        (
            permutation_df["importance_mean"]
            > best_params["importance_threshold"]
        )
        & (
            permutation_df["importance_std"]
            < best_params["stability_threshold"]
            * permutation_df["importance_mean"]
        )
    ]

    selected_original_features = final_features["original_feature"].tolist()

    train_permutation = train_df[
        ["TARGET"] + selected_original_features
    ].copy()
    test_permutation = test_df[selected_original_features].copy()

    analysis_time = time.time() - start_time

    print("=" * 50)
    print("Permutation Importance Results:")
    print(f"  Features Analyzed: {len(top_features_from_ranking):,}")
    print(f"  Features Selected: {len(selected_original_features):,}")
    print(
        f"  Selection Rate: {len(selected_original_features) / len(top_features_from_ranking):.1%}"
    )
    print(f"  Optimal Threshold: {best_params['importance_threshold']:.6f}")
    print(f"  Stability Ratio: {best_params['stability_threshold']:.2f}")
    print(f"  Selection Score: {study.best_value:.4f}")

    print("\nTop 5 Most Important Features:")
    for i, row in final_features.head(5).iterrows():
        print(
            f"  {row['original_feature'][:30]:<30} Impact: {row['importance_mean']:.6f} (±{row['importance_std']:.6f})"
        )

    print(f"\nAnalysis Time: {analysis_time:.2f}s")
    print("Permutation Analysis: COMPLETED")

    return {
        "train_selected": train_permutation,
        "test_selected": test_permutation,
        "selected_features": selected_original_features,
        "permutation_results": final_features,
        "best_params": best_params,
        "selection_score": study.best_value,
    }


def optimize_feature_selection(
    train_df,
    test_df,
    multi_rankings_data,
    permutation_features_data,
    sample_size=25000,
    n_trials=50,
    cv_folds=5,
    random_state=42,
    min_features=50,
    max_features_ratio=0.8,
):
    """Use Optuna to optimize feature subset selection through advanced hyperparameter optimization."""

    print("Optuna-Optimized Feature Selection...")
    print("=" * 50)

    start_time = time.time()

    X_train = train_df.drop("TARGET", axis=1)
    y_train = train_df["TARGET"]

    available_features = X_train.columns.tolist()
    permutation_rankings = permutation_features_data[
        "permutation_results"
    ].copy()

    print(
        f"Optimizing selection from {len(available_features):,} permutation-validated features..."
    )

    feature_name_mapping = multi_rankings_data["feature_name_mapping"]

    X_train_clean = X_train.copy()
    X_train_clean.columns = [
        feature_name_mapping.get(col, col) for col in X_train.columns
    ]

    sample_size_final = min(sample_size, len(X_train_clean))
    sample_idx = np.random.choice(
        len(X_train_clean), sample_size_final, replace=False
    )
    X_sample = X_train_clean.iloc[sample_idx]
    y_sample = y_train.iloc[sample_idx]

    max_features = min(
        int(len(available_features) * max_features_ratio),
        len(available_features),
    )

    def objective(trial):
        feature_count = trial.suggest_int(
            "feature_count", min_features, max_features
        )
        importance_weight = trial.suggest_float("importance_weight", 0.3, 0.8)
        stability_weight = 1.0 - importance_weight

        permutation_rankings["selection_score"] = importance_weight * (
            permutation_rankings["importance_mean"]
            / permutation_rankings["importance_mean"].max()
        ) + stability_weight * (
            1
            / (
                1
                + permutation_rankings["importance_std"]
                / permutation_rankings["importance_mean"]
            )
        )

        top_features = permutation_rankings.nlargest(
            feature_count, "selection_score"
        )["original_feature"].tolist()
        top_clean_features = [
            feature_name_mapping.get(feat, feat) for feat in top_features
        ]

        X_selected = X_sample[top_clean_features]

        model_type = trial.suggest_categorical(
            "model_type", ["lgb", "xgb", "rf"]
        )

        if model_type == "lgb":
            n_estimators = trial.suggest_int("n_estimators", 100, 300)
            max_depth = trial.suggest_int("max_depth", 6, 15)
            learning_rate = trial.suggest_float("learning_rate", 0.05, 0.2)

            model = lgb.LGBMClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            )

        elif model_type == "xgb":
            n_estimators = trial.suggest_int("n_estimators", 100, 300)
            max_depth = trial.suggest_int("max_depth", 4, 12)
            learning_rate = trial.suggest_float("learning_rate", 0.05, 0.2)

            model = xgb.XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                random_state=random_state,
                n_jobs=-1,
                verbosity=0,
                eval_metric="logloss",
            )

        else:
            n_estimators = trial.suggest_int("n_estimators", 100, 300)
            max_depth = trial.suggest_int("max_depth", 8, 20)

            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                n_jobs=-1,
            )

        cv_scores = cross_val_score(
            model,
            X_selected,
            y_sample,
            cv=cv_folds,
            scoring="roc_auc",
            n_jobs=-1,
        )

        feature_efficiency = cv_scores.mean() * np.sqrt(
            feature_count / len(available_features)
        )

        return feature_efficiency

    print(f"Running comprehensive optimization ({n_trials} trials)...")
    study = optuna.create_study(direction="maximize")
    study.optimize(
        objective, n_trials=n_trials, n_jobs=-1, show_progress_bar=False
    )

    best_params = study.best_params

    print("Applying optimal configuration...")
    permutation_rankings["selection_score"] = best_params[
        "importance_weight"
    ] * (
        permutation_rankings["importance_mean"]
        / permutation_rankings["importance_mean"].max()
    ) + (1 - best_params["importance_weight"]) * (
        1
        / (
            1
            + permutation_rankings["importance_std"]
            / permutation_rankings["importance_mean"]
        )
    )

    optimal_features = permutation_rankings.nlargest(
        best_params["feature_count"], "selection_score"
    )["original_feature"].tolist()

    train_optimized = train_df[["TARGET"] + optimal_features].copy()
    test_optimized = test_df[optimal_features].copy()

    final_model_params = {
        k: v
        for k, v in best_params.items()
        if k not in ["feature_count", "importance_weight", "model_type"]
    }

    if best_params["model_type"] == "lgb":
        final_model = lgb.LGBMClassifier(
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
            **final_model_params,
        )
    elif best_params["model_type"] == "xgb":
        final_model = xgb.XGBClassifier(
            random_state=random_state,
            n_jobs=-1,
            verbosity=0,
            eval_metric="logloss",
            **final_model_params,
        )
    else:
        final_model = RandomForestClassifier(
            random_state=random_state, n_jobs=-1, **final_model_params
        )

    X_final = X_sample[
        [feature_name_mapping.get(feat, feat) for feat in optimal_features]
    ]
    final_cv_scores = cross_val_score(
        final_model,
        X_final,
        y_sample,
        cv=cv_folds,
        scoring="roc_auc",
        n_jobs=-1,
    )

    optimization_time = time.time() - start_time

    print("=" * 50)
    print("Optuna Optimization Results:")
    print(
        f"  Features Selected: {len(optimal_features):,} from {len(available_features):,}"
    )
    print(
        f"  Selection Rate: {len(optimal_features) / len(available_features):.1%}"
    )
    print(f"  Best Model: {best_params['model_type'].upper()}")
    print(f"  Importance Weight: {best_params['importance_weight']:.3f}")
    print(
        f"  Final CV AUC: {final_cv_scores.mean():.4f} (±{final_cv_scores.std():.4f})"
    )
    print(f"  Optimization Score: {study.best_value:.4f}")

    print("\nTop 5 Optimally Selected Features:")
    top_selected = permutation_rankings.nlargest(5, "selection_score")
    for i, row in top_selected.iterrows():
        print(
            f"  {row['original_feature'][:30]:<30} Score: {row['selection_score']:.4f}"
        )

    print(f"\nOptimization Time: {optimization_time:.2f}s")
    print("Optuna Selection: COMPLETED")

    return {
        "train_optimized": train_optimized,
        "test_optimized": test_optimized,
        "selected_features": optimal_features,
        "best_params": best_params,
        "final_model": final_model,
        "cv_scores": final_cv_scores,
        "optimization_score": study.best_value,
    }


def select_neural_network_features(
    train_df,
    test_df,
    optuna_features_data,
    permutation_features_data,
    sample_size=40000,
    test_size=0.2,
    n_trials=20,
    epochs=60,
    final_epochs=100,
    batch_size=256,
    patience=8,
    final_patience=12,
    random_state=42,
):
    """Train neural networks with dropout to identify robust feature combinations."""

    print("Neural Network Feature Selection...")
    print("=" * 50)

    start_time = time.time()

    X_train = train_df.drop("TARGET", axis=1)
    y_train = train_df["TARGET"]

    available_features = X_train.columns.tolist()
    print(
        f"Analyzing {len(available_features):,} features with neural network robustness testing..."
    )

    print("Validating feature consistency...")
    optuna_selected_features = set(optuna_features_data["selected_features"])
    current_features = set(available_features)

    if optuna_selected_features != current_features:
        print(
            f"  Feature alignment: {len(optuna_selected_features & current_features)}/{len(optuna_selected_features)} match"
        )
        available_features = list(optuna_selected_features & current_features)
        X_train = X_train[available_features]

    print(f"  Confirmed features: {len(available_features)}")

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=available_features,
        index=X_train.index,
    )

    sample_size_final = min(sample_size, len(X_scaled))
    sample_idx = np.random.choice(
        len(X_scaled), sample_size_final, replace=False
    )
    X_sample = X_scaled.iloc[sample_idx]
    y_sample = y_train.iloc[sample_idx]

    X_train_nn, X_val_nn, y_train_nn, y_val_nn = train_test_split(
        X_sample,
        y_sample,
        test_size=test_size,
        stratify=y_sample,
        random_state=random_state,
    )

    feature_stability_scores = {}
    permutation_results = permutation_features_data["permutation_results"]

    for feature in available_features:
        if feature in permutation_results["original_feature"].values:
            feature_data = permutation_results[
                permutation_results["original_feature"] == feature
            ].iloc[0]
            stability_score = feature_data["importance_mean"] / (
                feature_data["importance_std"] + 1e-8
            )
        else:
            rf_temp = RandomForestClassifier(
                n_estimators=50, random_state=random_state, n_jobs=-1
            )
            rf_temp.fit(X_train[[feature]], y_train)
            stability_score = rf_temp.feature_importances_[0]

        feature_stability_scores[feature] = stability_score

    def create_network(n_features, dropout_rate, hidden_units, n_layers):
        model = Sequential()

        model.add(Input(shape=(n_features,)))
        model.add(Dense(hidden_units, activation="relu"))
        model.add(Dropout(dropout_rate))

        for _ in range(n_layers - 1):
            model.add(Dense(hidden_units // 2, activation="relu"))
            model.add(Dropout(dropout_rate))

        model.add(Dense(1, activation="sigmoid"))

        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss="binary_crossentropy",
            metrics=[AUC(name="auc")],
        )

        return model

    def objective(trial):
        n_features = trial.suggest_int(
            "n_features", 50, min(100, len(available_features))
        )
        dropout_rate = trial.suggest_float("dropout_rate", 0.2, 0.6)
        hidden_units = trial.suggest_categorical(
            "hidden_units", [64, 128, 256]
        )
        n_layers = trial.suggest_int("n_layers", 2, 4)

        stability_weight = trial.suggest_float("stability_weight", 0.3, 0.8)
        random_weight = 1.0 - stability_weight

        neural_scores = {}
        for feature in available_features:
            neural_scores[feature] = (
                stability_weight * feature_stability_scores[feature]
                + random_weight * np.random.uniform(0.8, 1.2)
            )

        sorted_features = sorted(
            neural_scores.items(), key=lambda x: x[1], reverse=True
        )
        selected_features = [feat for feat, _ in sorted_features[:n_features]]

        X_train_selected = X_train_nn[selected_features]
        X_val_selected = X_val_nn[selected_features]

        model = create_network(
            n_features, dropout_rate, hidden_units, n_layers
        )

        early_stopping = EarlyStopping(
            monitor="val_auc",
            patience=patience,
            restore_best_weights=True,
            mode="max",
        )

        history = model.fit(
            X_train_selected,
            y_train_nn,
            validation_data=(X_val_selected, y_val_nn),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=0,
        )

        available_metrics = list(history.history.keys())
        val_auc_key = None
        for key in available_metrics:
            if "val" in key and "auc" in key.lower():
                val_auc_key = key
                break

        if val_auc_key is None:
            return 0.5

        val_auc = max(history.history[val_auc_key])
        feature_efficiency = val_auc * np.sqrt(
            n_features / len(available_features)
        )

        return feature_efficiency

    print("Training neural networks with Optuna optimization...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params

    print("Building final neural network with optimal configuration...")
    stability_weight = best_params["stability_weight"]
    random_weight = 1.0 - stability_weight

    final_neural_scores = {}
    for feature in available_features:
        final_neural_scores[feature] = (
            stability_weight * feature_stability_scores[feature]
            + random_weight * np.random.uniform(0.8, 1.2)
        )

    sorted_final_features = sorted(
        final_neural_scores.items(), key=lambda x: x[1], reverse=True
    )
    neural_features_selected = [
        feat for feat, _ in sorted_final_features[: best_params["n_features"]]
    ]

    X_final = X_train_nn[neural_features_selected]
    X_val_final = X_val_nn[neural_features_selected]

    final_model = create_network(
        best_params["n_features"],
        best_params["dropout_rate"],
        best_params["hidden_units"],
        best_params["n_layers"],
    )

    early_stopping = EarlyStopping(
        monitor="val_auc",
        patience=final_patience,
        restore_best_weights=True,
        mode="max",
    )

    final_history = final_model.fit(
        X_final,
        y_train_nn,
        validation_data=(X_val_final, y_val_nn),
        epochs=final_epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=0,
    )

    available_metrics = list(final_history.history.keys())
    val_auc_key = None
    for key in available_metrics:
        if "val" in key and "auc" in key.lower():
            val_auc_key = key
            break

    final_val_auc = (
        max(final_history.history[val_auc_key]) if val_auc_key else 0.5
    )

    feature_importance_nn = []
    baseline_pred = final_model.predict(X_val_final, verbose=0)
    baseline_auc = roc_auc_score(y_val_nn, baseline_pred)

    print("Computing neural network feature importance...")
    for i, feature in enumerate(neural_features_selected):
        X_val_permuted = X_val_final.copy()
        X_val_permuted.iloc[:, i] = np.random.permutation(
            X_val_permuted.iloc[:, i]
        )

        permuted_pred = final_model.predict(X_val_permuted, verbose=0)
        permuted_auc = roc_auc_score(y_val_nn, permuted_pred)

        importance = baseline_auc - permuted_auc
        feature_importance_nn.append(
            {
                "feature": feature,
                "nn_importance": importance,
                "stability_score": feature_stability_scores[feature],
            }
        )

    nn_importance_df = pd.DataFrame(feature_importance_nn)
    nn_importance_df = nn_importance_df.sort_values(
        "nn_importance", ascending=False
    )

    train_neural = train_df[["TARGET"] + neural_features_selected].copy()
    test_neural = test_df[neural_features_selected].copy()

    neural_time = time.time() - start_time

    print("=" * 50)
    print("Neural Network Selection Results:")
    print(f"  Features Available: {len(available_features):,}")
    print(f"  Features Selected: {len(neural_features_selected):,}")
    print(
        f"  Optimal Architecture: {best_params['n_layers']} layers, {best_params['hidden_units']} units"
    )
    print(f"  Dropout Rate: {best_params['dropout_rate']:.3f}")
    print(f"  Stability Weight: {best_params['stability_weight']:.3f}")
    print(f"  Final Validation AUC: {final_val_auc:.4f}")
    print(f"  Optimization Score: {study.best_value:.4f}")

    print("\nTop 5 Neural Network Important Features:")
    for i, row in nn_importance_df.head(5).iterrows():
        print(
            f"  {row['feature'][:30]:<30} NN Impact: {row['nn_importance']:.6f}"
        )

    print(f"\nTraining Time: {neural_time:.2f}s")
    print("Neural Network Selection: COMPLETED")

    return {
        "train_neural": train_neural,
        "test_neural": test_neural,
        "selected_features": neural_features_selected,
        "nn_importance": nn_importance_df,
        "best_params": best_params,
        "final_model": final_model,
        "scaler": scaler,
        "validation_auc": final_val_auc,
        "optimization_score": study.best_value,
    }

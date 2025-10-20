import gc
import re
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import Birch, KMeans, MiniBatchKMeans
from sklearn.decomposition import IncrementalPCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler, StandardScaler


def categorize_features_comprehensive(train_df):
    """
    Categorize and analyze features by logical groups, identifying
    relationships and engineering opportunities.

    Parameters
    ----------
    train_df : DataFrame
        Training dataset with all features

    Returns
    -------
    None
        Prints comprehensive feature categorization with counts, missing
        patterns, and engineering insights
    """
    print("HIGH-LEVEL FEATURE CATEGORIZATION ANALYSIS")
    print("=" * 60)

    feature_categories = {
        "DEMOGRAPHIC": {
            "description": "Personal characteristics and demographics",
            "patterns": [
                "CODE_GENDER",
                "NAME_FAMILY_STATUS",
                "CNT_CHILDREN",
                "CNT_FAM_MEMBERS",
            ],
            "features": [],
        },
        "FINANCIAL_CORE": {
            "description": "Primary financial amounts and ratios",
            "patterns": [
                "AMT_INCOME_TOTAL",
                "AMT_CREDIT",
                "AMT_ANNUITY",
                "AMT_GOODS_PRICE",
            ],
            "features": [],
        },
        "CONTACT_INFO": {
            "description": "Communication and contact details",
            "patterns": [
                "FLAG_MOBIL",
                "FLAG_PHONE",
                "FLAG_EMAIL",
                "FLAG_EMP_PHONE",
                "FLAG_WORK_PHONE",
                "FLAG_CONT_MOBILE",
            ],
            "features": [],
        },
        "OWNERSHIP": {
            "description": "Asset ownership flags",
            "patterns": ["FLAG_OWN_CAR", "FLAG_OWN_REALTY", "OWN_CAR_AGE"],
            "features": [],
        },
        "EMPLOYMENT": {
            "description": "Employment and occupation information",
            "patterns": [
                "OCCUPATION_TYPE",
                "ORGANIZATION_TYPE",
                "DAYS_EMPLOYED",
                "NAME_INCOME_TYPE",
            ],
            "features": [],
        },
        "EDUCATION_HOUSING": {
            "description": "Education level and housing type",
            "patterns": ["NAME_EDUCATION_TYPE", "NAME_HOUSING_TYPE"],
            "features": [],
        },
        "APPLICATION_INFO": {
            "description": "Application process and contract details",
            "patterns": [
                "NAME_CONTRACT_TYPE",
                "NAME_TYPE_SUITE",
                "WEEKDAY_APPR_PROCESS_START",
                "HOUR_APPR_PROCESS_START",
            ],
            "features": [],
        },
        "TEMPORAL": {
            "description": "Time-based features (days/dates)",
            "patterns": [
                "DAYS_BIRTH",
                "DAYS_EMPLOYED",
                "DAYS_REGISTRATION",
                "DAYS_ID_PUBLISH",
                "DAYS_LAST_PHONE_CHANGE",
            ],
            "features": [],
        },
        "LOCATION": {
            "description": "Geographic and regional information",
            "patterns": [
                "REGION_POPULATION_RELATIVE",
                "REGION_RATING_CLIENT",
                "REG_REGION_NOT_LIVE_REGION",
                "REG_REGION_NOT_WORK_REGION",
                "LIVE_REGION_NOT_WORK_REGION",
                "REG_CITY_NOT_LIVE_CITY",
                "REG_CITY_NOT_WORK_CITY",
                "LIVE_CITY_NOT_WORK_CITY",
            ],
            "features": [],
        },
        "EXTERNAL_SOURCES": {
            "description": "External credit bureau scores",
            "patterns": ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"],
            "features": [],
        },
        "BUILDING_INFO": {
            "description": "Building and apartment characteristics",
            "patterns": [
                "APARTMENTS_",
                "BASEMENTAREA_",
                "YEARS_BEGINEXPLUATATION_",
                "YEARS_BUILD_",
                "COMMONAREA_",
                "ELEVATORS_",
                "ENTRANCES_",
                "FLOORSMAX_",
                "FLOORSMIN_",
                "LANDAREA_",
                "LIVINGAPARTMENTS_",
                "LIVINGAREA_",
                "NONLIVINGAPARTMENTS_",
                "NONLIVINGAREA_",
                "FONDKAPREMONT_MODE",
                "HOUSETYPE_MODE",
                "TOTALAREA_MODE",
                "WALLSMATERIAL_MODE",
                "EMERGENCYSTATE_MODE",
            ],
            "features": [],
        },
        "SOCIAL_CIRCLE": {
            "description": "Social network and environment",
            "patterns": [
                "OBS_30_CNT_SOCIAL_CIRCLE",
                "DEF_30_CNT_SOCIAL_CIRCLE",
                "OBS_60_CNT_SOCIAL_CIRCLE",
                "DEF_60_CNT_SOCIAL_CIRCLE",
            ],
            "features": [],
        },
        "DOCUMENTS": {
            "description": "Document submission flags",
            "patterns": ["FLAG_DOCUMENT_"],
            "features": [],
        },
        "CREDIT_BUREAU": {
            "description": "Credit bureau inquiry history",
            "patterns": ["AMT_REQ_CREDIT_BUREAU_"],
            "features": [],
        },
    }

    all_features = list(train_df.columns)
    categorized_features = set()

    for category, info in feature_categories.items():
        for pattern in info["patterns"]:
            matching_features = [
                col
                for col in all_features
                if pattern in col and col not in categorized_features
            ]
            info["features"].extend(matching_features)
            categorized_features.update(matching_features)

    uncategorized = [
        col
        for col in all_features
        if col not in categorized_features and col != "TARGET"
    ]
    if uncategorized:
        feature_categories["UNCATEGORIZED"] = {
            "description": "Features not matching standard patterns",
            "features": uncategorized,
        }

    print("FEATURE CATEGORY BREAKDOWN:")
    print("-" * 40)

    category_stats = {}
    total_features = len([col for col in all_features if col != "TARGET"])

    for category, info in feature_categories.items():
        features = info["features"]
        if len(features) > 0:
            missing_stats = []
            high_missing = []

            for feat in features:
                if feat in train_df.columns:
                    missing_pct = (
                        train_df[feat].isnull().sum() / len(train_df) * 100
                    )
                    missing_stats.append(missing_pct)
                    if missing_pct > 50:
                        high_missing.append((feat, missing_pct))

            avg_missing = (
                sum(missing_stats) / len(missing_stats) if missing_stats else 0
            )

            category_stats[category] = {
                "count": len(features),
                "percentage": len(features) / total_features * 100,
                "avg_missing": avg_missing,
                "high_missing_count": len(high_missing),
                "features": features,
            }

            print(f"\n{category} ({info['description']}):")
            print(
                f"  Features: {len(features)} "
                f"({len(features) / total_features * 100:.1f}% of total)"
            )
            print(f"  Avg Missing: {avg_missing:.1f}%")

            if len(high_missing) > 0:
                print(f"  High Missing (>50%): {len(high_missing)} features")
                high_missing_sorted = sorted(
                    high_missing, key=lambda x: x[1], reverse=True
                )
                for feat, missing_pct in high_missing_sorted[:3]:
                    print(f"    {feat}: {missing_pct:.1f}%")

            if len(features) <= 10:
                print(f"  Features: {', '.join(features)}")
            else:
                sample_features = ", ".join(features[:5])
                remaining_count = len(features) - 5
                print(
                    f"  Sample Features: {sample_features} ... "
                    f"(and {remaining_count} more)"
                )

    print("\nFEATURE ENGINEERING OPPORTUNITIES:")
    print("-" * 50)

    building_features = category_stats.get("BUILDING_INFO", {}).get("count", 0)
    if building_features > 0:
        print(
            f"Building Features ({building_features}): "
            "High missing rate suggests feature consolidation"
        )
        print("  → Aggregate building quality score")
        print("  → Building type categorical encoding")
        print("  → Missing pattern analysis (urban vs rural)")

    ext_sources = category_stats.get("EXTERNAL_SOURCES", {}).get("count", 0)
    if ext_sources > 0:
        print(
            f"External Sources ({ext_sources}): Critical predictive features"
        )
        print("  → Combined weighted score")
        print("  → Source availability flags")
        print("  → Missing pattern imputation")

    financial_features = category_stats.get("FINANCIAL_CORE", {}).get(
        "count", 0
    )
    if financial_features > 0:
        print(
            f"Financial Core ({financial_features}): Primary ratio opportunities"
        )
        print("  → Income/Credit ratio")
        print("  → Annuity/Income percentage")
        print("  → Credit/Goods price ratio")

    temporal_features = category_stats.get("TEMPORAL", {}).get("count", 0)
    if temporal_features > 0:
        print(
            f"Temporal Features ({temporal_features}): Age and duration calculations"
        )
        print("  → Age from DAYS_BIRTH")
        print("  → Employment duration (handle 365243 anomaly)")
        print("  → Registration/ID age calculations")

    document_features = category_stats.get("DOCUMENTS", {}).get("count", 0)
    if document_features > 0:
        print(
            f"Document Features ({document_features}): Behavioral aggregations"
        )
        print("  → Total documents submitted")
        print("  → Document completeness score")
        print("  → Document type clustering")

    print("\nCATEGORY PRIORITIES FOR FEATURE ENGINEERING:")
    print("-" * 50)

    priority_ranking = []
    for category, stats in category_stats.items():
        importance_score = 0

        if category in ["EXTERNAL_SOURCES", "FINANCIAL_CORE"]:
            importance_score += 10
        elif category in ["TEMPORAL", "DEMOGRAPHIC"]:
            importance_score += 8
        elif category in ["EMPLOYMENT", "BUILDING_INFO"]:
            importance_score += 6
        else:
            importance_score += 4

        if stats["avg_missing"] < 20:
            importance_score += 3
        elif stats["avg_missing"] < 50:
            importance_score += 1

        priority_ranking.append((category, importance_score, stats))

    priority_ranking.sort(key=lambda x: x[1], reverse=True)

    for i, (category, score, stats) in enumerate(priority_ranking[:8]):
        if score >= 10:
            priority = "HIGH"
        elif score >= 7:
            priority = "MEDIUM"
        else:
            priority = "LOW"
        print(
            f"{i + 1}. {category:<20} Score: {score:>2} [{priority}] "
            f"({stats['count']} features)"
        )


def prepare_previous_for_eda_aggregated(
    data, main_id="SK_ID_CURR", prev_id="SK_ID_PREV"
):
    """Prepare previous_application dataset for EDA with aggregated behavioral data to prevent memory explosion."""

    app_train = data["application_train"]
    previous_application = data["previous_application"]
    pos_cash_balance = data["POS_CASH_balance"]
    installments_payments = data["installments_payments"]
    credit_card_balance = data["credit_card_balance"]

    print("PREVIOUS APPLICATION EDA PREPARATION (AGGREGATED APPROACH)")
    print("=" * 80)

    print("STEP 1: BASE DATASET PREPARATION")
    print("-" * 40)
    base_customers = app_train[[main_id, "TARGET"]].copy()
    print(f"Application_train customers: {base_customers.shape[0]:,}")
    print(
        f"Target distribution: {base_customers['TARGET'].value_counts().to_dict()}"
    )

    print("\nSTEP 2: LEFT JOIN WITH PREVIOUS_APPLICATION")
    print("-" * 40)
    print(
        f"Previous_application records before join: {previous_application.shape[0]:,}"
    )
    print(
        f"Unique previous customers: {previous_application[main_id].nunique():,}"
    )

    prev_customers_in_app = (
        previous_application[main_id].isin(base_customers[main_id]).sum()
    )
    print(
        f"Previous records matching application_train: {prev_customers_in_app:,}"
    )

    prev_with_target = base_customers.merge(
        previous_application, on=main_id, how="left"
    )
    print(
        f"After previous_application left join: {prev_with_target.shape[0]:,} rows × {prev_with_target.shape[1]} columns"
    )

    customers_with_prev = prev_with_target[prev_id].notnull().sum()
    customers_without_prev = prev_with_target[prev_id].isnull().sum()
    print(f"Customers WITH previous data: {customers_with_prev:,}")
    print(f"Customers WITHOUT previous data: {customers_without_prev:,}")

    print("\nSTEP 3: AGGREGATE POS_CASH_BALANCE BY SK_ID_PREV")
    print("-" * 40)
    print(
        f"POS_CASH_balance records before aggregation: {pos_cash_balance.shape[0]:,}"
    )
    print(f"Unique POS_CASH IDs: {pos_cash_balance[prev_id].nunique():,}")

    pos_agg = (
        pos_cash_balance.groupby(prev_id)
        .agg(
            {
                "MONTHS_BALANCE": ["min", "max", "count"],
                "CNT_INSTALMENT": ["mean", "sum", "max"],
                "CNT_INSTALMENT_FUTURE": ["mean", "min"],
                "SK_DPD": ["mean", "max", "sum"],
                "SK_DPD_DEF": ["mean", "max", "sum"],
            }
        )
        .round(3)
    )

    pos_agg.columns = ["_".join(col).strip() for col in pos_agg.columns]
    pos_agg = pos_agg.add_prefix("POS_")
    pos_agg = pos_agg.reset_index()

    print(
        f"POS_CASH aggregated shape: {pos_agg.shape[0]:,} rows × {pos_agg.shape[1]} columns"
    )

    print("\nSTEP 4: AGGREGATE INSTALLMENTS_PAYMENTS BY SK_ID_PREV")
    print("-" * 40)
    print(
        f"Installments_payments records before aggregation: {installments_payments.shape[0]:,}"
    )
    print(
        f"Unique installments IDs: {installments_payments[prev_id].nunique():,}"
    )

    inst_agg = (
        installments_payments.groupby(prev_id)
        .agg(
            {
                "NUM_INSTALMENT_VERSION": ["max", "nunique"],
                "NUM_INSTALMENT_NUMBER": ["max", "count"],
                "AMT_INSTALMENT": ["mean", "sum", "max"],
                "AMT_PAYMENT": ["mean", "sum", "max"],
                "DAYS_INSTALMENT": ["min", "max"],
                "DAYS_ENTRY_PAYMENT": ["min", "max"],
            }
        )
        .round(3)
    )

    inst_agg.columns = ["_".join(col).strip() for col in inst_agg.columns]
    inst_agg = inst_agg.add_prefix("INST_")
    inst_agg = inst_agg.reset_index()

    print(
        f"Installments aggregated shape: {inst_agg.shape[0]:,} rows × {inst_agg.shape[1]} columns"
    )

    print("\nSTEP 5: AGGREGATE CREDIT_CARD_BALANCE BY SK_ID_PREV")
    print("-" * 40)
    print(
        f"Credit_card_balance records before aggregation: {credit_card_balance.shape[0]:,}"
    )
    print(
        f"Unique credit_card IDs: {credit_card_balance[prev_id].nunique():,}"
    )

    cc_agg = (
        credit_card_balance.groupby(prev_id)
        .agg(
            {
                "MONTHS_BALANCE": ["min", "max", "count"],
                "AMT_BALANCE": ["mean", "max", "min"],
                "AMT_CREDIT_LIMIT_ACTUAL": ["mean", "max"],
                "AMT_DRAWINGS_ATM_CURRENT": ["mean", "sum", "max"],
                "AMT_DRAWINGS_CURRENT": ["mean", "sum", "max"],
                "AMT_DRAWINGS_OTHER_CURRENT": ["mean", "sum"],
                "AMT_DRAWINGS_POS_CURRENT": ["mean", "sum", "max"],
                "AMT_PAYMENT_CURRENT": ["mean", "sum", "max"],
                "CNT_DRAWINGS_ATM_CURRENT": ["mean", "sum", "max"],
                "CNT_DRAWINGS_CURRENT": ["mean", "sum", "max"],
                "CNT_DRAWINGS_OTHER_CURRENT": ["mean", "sum"],
                "CNT_DRAWINGS_POS_CURRENT": ["mean", "sum", "max"],
                "SK_DPD": ["mean", "max", "sum"],
                "SK_DPD_DEF": ["mean", "max", "sum"],
            }
        )
        .round(3)
    )

    cc_agg.columns = ["_".join(col).strip() for col in cc_agg.columns]
    cc_agg = cc_agg.add_prefix("CC_")
    cc_agg = cc_agg.reset_index()

    print(
        f"Credit_card aggregated shape: {cc_agg.shape[0]:,} rows × {cc_agg.shape[1]} columns"
    )

    print("\nSTEP 6: FINAL JOINS WITH AGGREGATED DATA")
    print("-" * 40)

    with_pos = prev_with_target.merge(pos_agg, on=prev_id, how="left")
    print(
        f"After POS aggregated join: {with_pos.shape[0]:,} rows × {with_pos.shape[1]} columns"
    )

    with_inst = with_pos.merge(inst_agg, on=prev_id, how="left")
    print(
        f"After installments aggregated join: {with_inst.shape[0]:,} rows × {with_inst.shape[1]} columns"
    )

    final_dataset = with_inst.merge(cc_agg, on=prev_id, how="left")
    print(
        f"After credit_card aggregated join: {final_dataset.shape[0]:,} rows × {final_dataset.shape[1]} columns"
    )

    print("\nFINAL COVERAGE SUMMARY:")
    print("-" * 40)
    customers_no_prev = final_dataset[prev_id].isnull().sum()
    customers_with_pos = (
        final_dataset["POS_MONTHS_BALANCE_count"].notnull().sum()
    )
    customers_with_inst = (
        final_dataset["INST_NUM_INSTALMENT_VERSION_max"].notnull().sum()
    )
    customers_with_cc = (
        final_dataset["CC_MONTHS_BALANCE_count"].notnull().sum()
    )

    print(
        f"Customers with NO previous data: {customers_no_prev:,} ({customers_no_prev / final_dataset.shape[0] * 100:.1f}%)"
    )
    print(
        f"Customers with POS_CASH data: {customers_with_pos:,} ({customers_with_pos / final_dataset.shape[0] * 100:.1f}%)"
    )
    print(
        f"Customers with INSTALLMENTS data: {customers_with_inst:,} ({customers_with_inst / final_dataset.shape[0] * 100:.1f}%)"
    )
    print(
        f"Customers with CREDIT_CARD data: {customers_with_cc:,} ({customers_with_cc / final_dataset.shape[0] * 100:.1f}%)"
    )

    print("\nPREVIOUS APPLICATION EDA DATASET READY (MEMORY-EFFICIENT)")
    print("=" * 80)

    return final_dataset


def create_mathematical_features(data):
    """Create advanced mathematical features with safe operations, integrity checks, and comprehensive validation."""

    print("Creating Mathematical Features...")
    print("=" * 40)

    for dataset_name in ["application_train", "application_test"]:
        df = data[dataset_name].copy()
        initial_features = df.shape[1]
        initial_rows = df.shape[0]

        df["CREDIT_INCOME_RATIO_MISSING"] = (df["AMT_INCOME_TOTAL"] == 0) | df[
            "AMT_INCOME_TOTAL"
        ].isnull()
        valid_credit_income = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
        valid_credit_income = valid_credit_income[
            np.isfinite(valid_credit_income)
        ]
        default_credit_income = (
            valid_credit_income.median()
            if len(valid_credit_income) > 0
            else 1.0
        )
        df["CREDIT_INCOME_RATIO"] = np.where(
            df["CREDIT_INCOME_RATIO_MISSING"],
            default_credit_income,
            df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"],
        )

        df["ANNUITY_INCOME_RATIO_MISSING"] = (
            (df["AMT_INCOME_TOTAL"] == 0)
            | df["AMT_INCOME_TOTAL"].isnull()
            | df["AMT_ANNUITY"].isnull()
        )
        valid_annuity_income = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
        valid_annuity_income = valid_annuity_income[
            np.isfinite(valid_annuity_income)
        ]
        default_annuity_income = (
            valid_annuity_income.median()
            if len(valid_annuity_income) > 0
            else 0.1
        )
        df["ANNUITY_INCOME_RATIO"] = np.where(
            df["ANNUITY_INCOME_RATIO_MISSING"],
            default_annuity_income,
            df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"],
        )

        df["CREDIT_TERM_MISSING"] = (df["AMT_ANNUITY"] == 0) | df[
            "AMT_ANNUITY"
        ].isnull()
        valid_credit_term = df["AMT_CREDIT"] / df["AMT_ANNUITY"]
        valid_credit_term = valid_credit_term[np.isfinite(valid_credit_term)]
        default_credit_term = (
            valid_credit_term.median() if len(valid_credit_term) > 0 else 36.0
        )
        df["CREDIT_TERM"] = np.where(
            df["CREDIT_TERM_MISSING"],
            default_credit_term,
            df["AMT_CREDIT"] / df["AMT_ANNUITY"],
        )

        df["INCOME_PER_PERSON_MISSING"] = (df["CNT_FAM_MEMBERS"] == 0) | df[
            "CNT_FAM_MEMBERS"
        ].isnull()
        valid_income_person = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"]
        valid_income_person = valid_income_person[
            np.isfinite(valid_income_person)
        ]
        default_income_person = (
            valid_income_person.median()
            if len(valid_income_person) > 0
            else df["AMT_INCOME_TOTAL"].median()
        )
        df["INCOME_PER_PERSON"] = np.where(
            df["INCOME_PER_PERSON_MISSING"],
            default_income_person,
            df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"],
        )

        df["PAYMENT_RATE_MISSING"] = (
            (df["AMT_CREDIT"] == 0)
            | df["AMT_CREDIT"].isnull()
            | df["AMT_ANNUITY"].isnull()
        )
        valid_payment_rate = df["AMT_ANNUITY"] / df["AMT_CREDIT"]
        valid_payment_rate = valid_payment_rate[
            np.isfinite(valid_payment_rate)
        ]
        default_payment_rate = (
            valid_payment_rate.median()
            if len(valid_payment_rate) > 0
            else 0.05
        )
        df["PAYMENT_RATE"] = np.where(
            df["PAYMENT_RATE_MISSING"],
            default_payment_rate,
            df["AMT_ANNUITY"] / df["AMT_CREDIT"],
        )

        df["DAYS_BIRTH_NORM"] = -df["DAYS_BIRTH"] / 365.25
        df["DAYS_EMPLOYED_NORM"] = df["DAYS_EMPLOYED"] / 365.25

        df["EMPLOYMENT_RATIO_MISSING"] = (df["DAYS_BIRTH_NORM"] == 0) | df[
            "DAYS_BIRTH_NORM"
        ].isnull()
        valid_employment = df["DAYS_EMPLOYED_NORM"] / df["DAYS_BIRTH_NORM"]
        valid_employment = valid_employment[np.isfinite(valid_employment)]
        default_employment = (
            valid_employment.median() if len(valid_employment) > 0 else 0.5
        )
        df["EMPLOYMENT_RATIO"] = np.where(
            df["EMPLOYMENT_RATIO_MISSING"],
            default_employment,
            df["DAYS_EMPLOYED_NORM"] / df["DAYS_BIRTH_NORM"],
        )

        ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
        df["EXT_SOURCES_MEAN"] = df[ext_cols].mean(axis=1)
        df["EXT_SOURCES_STD"] = df[ext_cols].std(axis=1)
        df["EXT_SOURCES_PROD"] = df[ext_cols].prod(axis=1)
        df["EXT_SOURCES_WEIGHTED"] = (
            df["EXT_SOURCE_1"] * 2
            + df["EXT_SOURCE_2"]
            + df["EXT_SOURCE_3"] * 3
        )

        df["EXT_SOURCE_1_2_RATIO_MISSING"] = (
            (df["EXT_SOURCE_2"] == 0)
            | df["EXT_SOURCE_2"].isnull()
            | df["EXT_SOURCE_1"].isnull()
        )
        valid_ext_ratio = df["EXT_SOURCE_1"] / df["EXT_SOURCE_2"]
        valid_ext_ratio = valid_ext_ratio[np.isfinite(valid_ext_ratio)]
        default_ext_ratio = (
            valid_ext_ratio.median() if len(valid_ext_ratio) > 0 else 1.0
        )
        df["EXT_SOURCE_1_2_RATIO"] = np.where(
            df["EXT_SOURCE_1_2_RATIO_MISSING"],
            default_ext_ratio,
            df["EXT_SOURCE_1"] / df["EXT_SOURCE_2"],
        )

        df["SCORE2_TO_CREDIT_RATIO_MISSING"] = (
            (df["AMT_CREDIT"] == 0)
            | df["AMT_CREDIT"].isnull()
            | df["EXT_SOURCE_2"].isnull()
        )
        valid_score2_credit = df["EXT_SOURCE_2"] / df["AMT_CREDIT"]
        valid_score2_credit = valid_score2_credit[
            np.isfinite(valid_score2_credit)
        ]
        default_score2_credit = (
            valid_score2_credit.median()
            if len(valid_score2_credit) > 0
            else 1e-6
        )
        df["SCORE2_TO_CREDIT_RATIO"] = np.where(
            df["SCORE2_TO_CREDIT_RATIO_MISSING"],
            default_score2_credit,
            df["EXT_SOURCE_2"] / df["AMT_CREDIT"],
        )

        docs = [f for f in df.columns if "FLAG_DOC" in f]
        df["DOCUMENT_COUNT"] = df[docs].sum(axis=1)

        age_bins = [-np.inf, 9855, 14600, 18250, 23725, 36135, np.inf]
        df["AGE_RANGE"] = pd.cut(-df["DAYS_BIRTH"], bins=age_bins).cat.codes

        new_features = df.shape[1] - initial_features
        new_feature_names = [
            col for col in df.columns if col not in data[dataset_name].columns
        ]

        inf_count = sum(
            np.isinf(df[col]).sum()
            for col in new_feature_names
            if df[col].dtype in ["float64", "float32"]
        )
        nan_count = sum(df[col].isnull().sum() for col in new_feature_names)
        overflow_count = sum(
            (np.abs(df[col]) > 1e10).sum()
            for col in new_feature_names
            if df[col].dtype in ["float64", "float32", "int64", "int32"]
        )

        ratio_features = [
            "CREDIT_INCOME_RATIO",
            "ANNUITY_INCOME_RATIO",
            "PAYMENT_RATE",
            "EXT_SOURCE_1_2_RATIO",
        ]
        ratio_stats = []
        for feat in ratio_features:
            if feat in df.columns:
                valid_vals = df[feat][np.isfinite(df[feat])]
                if len(valid_vals) > 0:
                    q1, q99 = np.percentile(valid_vals, [1, 99])
                    ratio_stats.append(
                        f"{feat}: [{valid_vals.min():.3f}, {q99:.3f}]"
                    )

        assert df.shape[0] == initial_rows, (
            f"Row count mismatch: {df.shape[0]} vs {initial_rows}"
        )
        assert inf_count == 0, f"Infinite values detected: {inf_count}"
        assert overflow_count == 0, (
            f"Overflow values detected: {overflow_count}"
        )

        data[dataset_name] = df
        print(f"{dataset_name}: +{new_features} features | Shape: {df.shape}")
        print(
            f"  Quality: INF={inf_count}, NaN={nan_count}, Overflow={overflow_count}"
        )
        print(f"  Key ratios: {' | '.join(ratio_stats[:2])}")
        print(
            f"  Age range: [{df['DAYS_BIRTH_NORM'].min():.1f}, {df['DAYS_BIRTH_NORM'].max():.1f}] years"
        )
        print(
            f"  Missing flags: {sum(1 for col in df.columns if col.endswith('_MISSING'))} created"
        )

    print("Mathematical Features: COMPLETED")


def engineer_bureau_features(data):
    """Engineer advanced bureau features with hierarchical aggregations, credit behavior patterns, and active/closed segmentation."""

    print("Engineering Bureau Features...")
    print("=" * 40)

    bureau = data["bureau"].copy()
    bureau_balance = data["bureau_balance"].copy()
    initial_bureau_rows = bureau.shape[0]

    print("Creating bureau engineered features...")

    bureau["CREDIT_DURATION_MISSING"] = (
        bureau["DAYS_CREDIT_ENDDATE"].isnull().astype("uint8")
    )
    valid_duration = -bureau["DAYS_CREDIT"] + bureau["DAYS_CREDIT_ENDDATE"]
    valid_duration = valid_duration[np.isfinite(valid_duration)]
    default_duration = (
        valid_duration.median() if len(valid_duration) > 0 else 365.0
    )
    bureau["CREDIT_DURATION"] = np.where(
        bureau["CREDIT_DURATION_MISSING"],
        default_duration,
        -bureau["DAYS_CREDIT"] + bureau["DAYS_CREDIT_ENDDATE"],
    )
    bureau.loc[np.isinf(bureau["CREDIT_DURATION"]), "CREDIT_DURATION"] = (
        default_duration
    )

    bureau["ENDDATE_DIF_MISSING"] = (
        bureau["DAYS_CREDIT_ENDDATE"].isnull()
        | bureau["DAYS_ENDDATE_FACT"].isnull()
    ).astype("uint8")
    valid_enddate_dif = (
        bureau["DAYS_CREDIT_ENDDATE"] - bureau["DAYS_ENDDATE_FACT"]
    )
    valid_enddate_dif = valid_enddate_dif[np.isfinite(valid_enddate_dif)]
    default_enddate_dif = (
        valid_enddate_dif.median() if len(valid_enddate_dif) > 0 else 0.0
    )
    bureau["ENDDATE_DIF"] = np.where(
        bureau["ENDDATE_DIF_MISSING"],
        default_enddate_dif,
        bureau["DAYS_CREDIT_ENDDATE"] - bureau["DAYS_ENDDATE_FACT"],
    )
    bureau.loc[np.isinf(bureau["ENDDATE_DIF"]), "ENDDATE_DIF"] = (
        default_enddate_dif
    )

    bureau["DEBT_CREDIT_RATIO_MISSING"] = (
        (bureau["AMT_CREDIT_SUM"] == 0)
        | bureau["AMT_CREDIT_SUM"].isnull()
        | bureau["AMT_CREDIT_SUM_DEBT"].isnull()
    ).astype("uint8")
    valid_mask = ~bureau["DEBT_CREDIT_RATIO_MISSING"].astype(bool)
    if valid_mask.any():
        valid_debt_credit = (
            bureau.loc[valid_mask, "AMT_CREDIT_SUM_DEBT"]
            / bureau.loc[valid_mask, "AMT_CREDIT_SUM"]
        )
        valid_debt_credit = valid_debt_credit[np.isfinite(valid_debt_credit)]
        default_debt_credit = (
            valid_debt_credit.median() if len(valid_debt_credit) > 0 else 0.5
        )
    else:
        default_debt_credit = 0.5
    bureau["DEBT_CREDIT_RATIO"] = np.where(
        bureau["DEBT_CREDIT_RATIO_MISSING"],
        default_debt_credit,
        bureau["AMT_CREDIT_SUM_DEBT"] / bureau["AMT_CREDIT_SUM"],
    )
    bureau.loc[np.isinf(bureau["DEBT_CREDIT_RATIO"]), "DEBT_CREDIT_RATIO"] = (
        default_debt_credit
    )

    bureau["CREDIT_TO_ANNUITY_RATIO_MISSING"] = (
        (bureau["AMT_ANNUITY"] == 0)
        | bureau["AMT_ANNUITY"].isnull()
        | bureau["AMT_CREDIT_SUM"].isnull()
    ).astype("uint8")
    valid_mask = ~bureau["CREDIT_TO_ANNUITY_RATIO_MISSING"].astype(bool)
    if valid_mask.any():
        valid_credit_annuity = (
            bureau.loc[valid_mask, "AMT_CREDIT_SUM"]
            / bureau.loc[valid_mask, "AMT_ANNUITY"]
        )
        valid_credit_annuity = valid_credit_annuity[
            np.isfinite(valid_credit_annuity)
        ]
        default_credit_annuity = (
            valid_credit_annuity.median()
            if len(valid_credit_annuity) > 0
            else 20.0
        )
    else:
        default_credit_annuity = 20.0
    bureau["CREDIT_TO_ANNUITY_RATIO"] = np.where(
        bureau["CREDIT_TO_ANNUITY_RATIO_MISSING"],
        default_credit_annuity,
        bureau["AMT_CREDIT_SUM"] / bureau["AMT_ANNUITY"],
    )
    bureau.loc[
        np.isinf(bureau["CREDIT_TO_ANNUITY_RATIO"]), "CREDIT_TO_ANNUITY_RATIO"
    ] = default_credit_annuity

    bureau["BUREAU_IS_DPD"] = (bureau["CREDIT_DAY_OVERDUE"] > 0).astype(
        "uint8"
    )
    bureau["BUREAU_IS_DPD_OVER120"] = (
        bureau["CREDIT_DAY_OVERDUE"] > 120
    ).astype("uint8")

    print("Processing bureau balance aggregations...")
    bb_agg = (
        bureau_balance.groupby("SK_ID_BUREAU")
        .agg(
            {
                "MONTHS_BALANCE": ["min", "max", "mean", "count"],
                "STATUS": lambda x: (x == "C").sum() / len(x)
                if len(x) > 0
                else 0,
            }
        )
        .reset_index()
    )
    bb_agg.columns = ["SK_ID_BUREAU"] + [
        f"BB_{col[0]}_{col[1].upper()}"
        if col[1] != "<lambda>"
        else "BB_STATUS_CLOSED_RATIO"
        for col in bb_agg.columns[1:]
    ]

    bureau = bureau.merge(bb_agg, on="SK_ID_BUREAU", how="left")

    print("Creating main bureau aggregations...")
    num_agg = {
        "DAYS_CREDIT": ["min", "max", "mean", "var"],
        "DAYS_CREDIT_ENDDATE": ["min", "max", "mean"],
        "DAYS_CREDIT_UPDATE": ["mean"],
        "CREDIT_DAY_OVERDUE": ["max", "mean"],
        "AMT_CREDIT_MAX_OVERDUE": ["mean", "max"],
        "AMT_CREDIT_SUM": ["max", "mean", "sum"],
        "AMT_CREDIT_SUM_DEBT": ["max", "mean", "sum"],
        "AMT_CREDIT_SUM_OVERDUE": ["mean", "max", "sum"],
        "AMT_CREDIT_SUM_LIMIT": ["mean", "sum"],
        "AMT_ANNUITY": ["max", "mean", "sum"],
        "CNT_CREDIT_PROLONG": ["sum"],
        "CREDIT_DURATION": ["mean", "max"],
        "ENDDATE_DIF": ["mean"],
        "DEBT_CREDIT_RATIO": ["mean", "max"],
        "CREDIT_TO_ANNUITY_RATIO": ["mean"],
        "BUREAU_IS_DPD": ["mean", "sum"],
        "BUREAU_IS_DPD_OVER120": ["mean", "sum"],
        "BB_MONTHS_BALANCE_MEAN": ["mean"],
        "BB_STATUS_CLOSED_RATIO": ["mean"],
        "SK_ID_BUREAU": ["count"],
    }

    bureau_agg = bureau.groupby("SK_ID_CURR").agg(num_agg).reset_index()
    bureau_agg.columns = ["SK_ID_CURR"] + [
        f"BUREAU_{col[0]}_{col[1].upper()}" for col in bureau_agg.columns[1:]
    ]

    print("Creating active/closed credit segmentations...")
    active_bureau = bureau[bureau["CREDIT_ACTIVE"] == "Active"]
    if len(active_bureau) > 0:
        active_agg = (
            active_bureau.groupby("SK_ID_CURR")
            .agg(
                {
                    "AMT_CREDIT_SUM": ["sum", "mean"],
                    "AMT_CREDIT_SUM_DEBT": ["sum", "mean"],
                    "CREDIT_DAY_OVERDUE": ["mean", "max"],
                    "SK_ID_BUREAU": ["count"],
                }
            )
            .reset_index()
        )
        active_agg.columns = ["SK_ID_CURR"] + [
            f"BUREAU_ACTIVE_{col[0]}_{col[1].upper()}"
            for col in active_agg.columns[1:]
        ]
        bureau_agg = bureau_agg.merge(active_agg, on="SK_ID_CURR", how="left")

    closed_bureau = bureau[bureau["CREDIT_ACTIVE"] == "Closed"]
    if len(closed_bureau) > 0:
        closed_agg = (
            closed_bureau.groupby("SK_ID_CURR")
            .agg(
                {
                    "AMT_CREDIT_SUM": ["sum", "mean"],
                    "DAYS_CREDIT": ["mean"],
                    "SK_ID_BUREAU": ["count"],
                }
            )
            .reset_index()
        )
        closed_agg.columns = ["SK_ID_CURR"] + [
            f"BUREAU_CLOSED_{col[0]}_{col[1].upper()}"
            for col in closed_agg.columns[1:]
        ]
        bureau_agg = bureau_agg.merge(closed_agg, on="SK_ID_CURR", how="left")

    bureau_feature_names = [
        col for col in bureau_agg.columns if col != "SK_ID_CURR"
    ]
    numeric_cols = [
        col
        for col in bureau_feature_names
        if bureau_agg[col].dtype in ["float64", "float32", "int64", "int32"]
    ]

    for col in numeric_cols:
        bureau_agg.loc[np.isinf(bureau_agg[col]), col] = 0
        bureau_agg.loc[np.abs(bureau_agg[col]) > 1e15, col] = 0

    inf_count = sum(np.isinf(bureau_agg[col]).sum() for col in numeric_cols)
    nan_count = sum(
        bureau_agg[col].isnull().sum() for col in bureau_feature_names
    )
    overflow_count = sum(
        (np.abs(bureau_agg[col]) > 1e10).sum() for col in numeric_cols
    )

    key_features = [
        "BUREAU_AMT_CREDIT_SUM_SUM",
        "BUREAU_AMT_CREDIT_SUM_DEBT_SUM",
        "BUREAU_CREDIT_DAY_OVERDUE_MAX",
    ]
    feature_stats = []
    for feat in key_features:
        if feat in bureau_agg.columns:
            valid_vals = bureau_agg[feat][np.isfinite(bureau_agg[feat])]
            if len(valid_vals) > 0:
                q25, q75 = np.percentile(valid_vals, [25, 75])
                outliers = len(
                    valid_vals[
                        (valid_vals < q25 - 1.5 * (q75 - q25))
                        | (valid_vals > q75 + 1.5 * (q75 - q25))
                    ]
                )
                feature_stats.append(
                    f"{feat.replace('BUREAU_', '')}: [{valid_vals.min():.0f}, {valid_vals.max():.0f}] | Outliers: {outliers}"
                )

    assert bureau.shape[0] == initial_bureau_rows
    assert inf_count == 0
    assert overflow_count == 0
    assert bureau_agg.shape[0] > 0

    print("Merging bureau features to main datasets...")
    for dataset_name in ["application_train", "application_test"]:
        initial_cols = data[dataset_name].shape[1]
        initial_rows = data[dataset_name].shape[0]
        data[dataset_name] = data[dataset_name].merge(
            bureau_agg, on="SK_ID_CURR", how="left"
        )
        new_features = data[dataset_name].shape[1] - initial_cols

        assert data[dataset_name].shape[0] == initial_rows

        print(
            f"{dataset_name}: +{new_features} bureau features | Shape: {data[dataset_name].shape}"
        )

    print(
        f"Bureau Quality: INF={inf_count}, NaN={nan_count:,}, Overflow={overflow_count}"
    )
    print(f"Key stats: {' | '.join(feature_stats[:2])}")
    missing_flags = sum(
        1 for col in bureau.columns if col.endswith("_MISSING")
    )
    print(
        f"Missing flags: {missing_flags} created | Feature distribution: mean={bureau_agg[numeric_cols].mean().mean():.2f}"
    )
    print("Bureau Features: COMPLETED")


def engineer_previous_application_features(data):
    """Engineer previous application features with categorical encoding, financial ratios, and advanced segmentation patterns."""

    print("Engineering Previous Application Features...")
    print("=" * 50)

    prev = data["previous_application"].copy()
    initial_prev_rows = prev.shape[0]

    print("Creating categorical encodings and cleaning...")
    prev = pd.get_dummies(prev, dummy_na=True, dtype=np.uint8)
    cat_cols = [col for col in prev.columns if prev[col].dtype == "uint8"]

    days_columns = [
        "DAYS_FIRST_DRAWING",
        "DAYS_FIRST_DUE",
        "DAYS_LAST_DUE_1ST_VERSION",
        "DAYS_LAST_DUE",
        "DAYS_TERMINATION",
    ]
    prev[days_columns] = prev[days_columns].replace(365243, np.nan)

    print("Creating financial ratio features...")

    prev["APP_CREDIT_PERC_MISSING"] = (
        (prev["AMT_CREDIT"] == 0)
        | prev["AMT_CREDIT"].isnull()
        | prev["AMT_APPLICATION"].isnull()
    ).astype("uint8")
    valid_mask = ~prev["APP_CREDIT_PERC_MISSING"].astype(bool)
    if valid_mask.any():
        valid_app_credit = (
            prev.loc[valid_mask, "AMT_APPLICATION"]
            / prev.loc[valid_mask, "AMT_CREDIT"]
        )
        valid_app_credit = valid_app_credit[np.isfinite(valid_app_credit)]
        default_app_credit = (
            valid_app_credit.median() if len(valid_app_credit) > 0 else 1.0
        )
    else:
        default_app_credit = 1.0
    prev["APP_CREDIT_PERC"] = np.where(
        prev["APP_CREDIT_PERC_MISSING"],
        default_app_credit,
        prev["AMT_APPLICATION"] / prev["AMT_CREDIT"],
    )
    prev.loc[np.isinf(prev["APP_CREDIT_PERC"]), "APP_CREDIT_PERC"] = (
        default_app_credit
    )

    prev["APPLICATION_CREDIT_DIFF"] = (
        prev["AMT_APPLICATION"] - prev["AMT_CREDIT"]
    )

    prev["CREDIT_TO_ANNUITY_RATIO_MISSING"] = (
        (prev["AMT_ANNUITY"] == 0)
        | prev["AMT_ANNUITY"].isnull()
        | prev["AMT_CREDIT"].isnull()
    ).astype("uint8")
    valid_mask = ~prev["CREDIT_TO_ANNUITY_RATIO_MISSING"].astype(bool)
    if valid_mask.any():
        valid_credit_annuity = (
            prev.loc[valid_mask, "AMT_CREDIT"]
            / prev.loc[valid_mask, "AMT_ANNUITY"]
        )
        valid_credit_annuity = valid_credit_annuity[
            np.isfinite(valid_credit_annuity)
        ]
        default_credit_annuity = (
            valid_credit_annuity.median()
            if len(valid_credit_annuity) > 0
            else 20.0
        )
    else:
        default_credit_annuity = 20.0
    prev["CREDIT_TO_ANNUITY_RATIO"] = np.where(
        prev["CREDIT_TO_ANNUITY_RATIO_MISSING"],
        default_credit_annuity,
        prev["AMT_CREDIT"] / prev["AMT_ANNUITY"],
    )
    prev.loc[
        np.isinf(prev["CREDIT_TO_ANNUITY_RATIO"]), "CREDIT_TO_ANNUITY_RATIO"
    ] = default_credit_annuity

    prev["DOWN_PAYMENT_TO_CREDIT_MISSING"] = (
        (prev["AMT_CREDIT"] == 0)
        | prev["AMT_CREDIT"].isnull()
        | prev["AMT_DOWN_PAYMENT"].isnull()
    ).astype("uint8")
    valid_mask = ~prev["DOWN_PAYMENT_TO_CREDIT_MISSING"].astype(bool)
    if valid_mask.any():
        valid_down_credit = (
            prev.loc[valid_mask, "AMT_DOWN_PAYMENT"]
            / prev.loc[valid_mask, "AMT_CREDIT"]
        )
        valid_down_credit = valid_down_credit[np.isfinite(valid_down_credit)]
        default_down_credit = (
            valid_down_credit.median() if len(valid_down_credit) > 0 else 0.1
        )
    else:
        default_down_credit = 0.1
    prev["DOWN_PAYMENT_TO_CREDIT"] = np.where(
        prev["DOWN_PAYMENT_TO_CREDIT_MISSING"],
        default_down_credit,
        prev["AMT_DOWN_PAYMENT"] / prev["AMT_CREDIT"],
    )
    prev.loc[
        np.isinf(prev["DOWN_PAYMENT_TO_CREDIT"]), "DOWN_PAYMENT_TO_CREDIT"
    ] = default_down_credit

    prev["GOODS_PRICE_RATIO_MISSING"] = (
        (prev["AMT_CREDIT"] == 0)
        | prev["AMT_CREDIT"].isnull()
        | prev["AMT_GOODS_PRICE"].isnull()
    ).astype("uint8")
    valid_mask = ~prev["GOODS_PRICE_RATIO_MISSING"].astype(bool)
    if valid_mask.any():
        valid_goods_ratio = (
            prev.loc[valid_mask, "AMT_GOODS_PRICE"]
            / prev.loc[valid_mask, "AMT_CREDIT"]
        )
        valid_goods_ratio = valid_goods_ratio[np.isfinite(valid_goods_ratio)]
        default_goods_ratio = (
            valid_goods_ratio.median() if len(valid_goods_ratio) > 0 else 1.0
        )
    else:
        default_goods_ratio = 1.0
    prev["GOODS_PRICE_RATIO"] = np.where(
        prev["GOODS_PRICE_RATIO_MISSING"],
        default_goods_ratio,
        prev["AMT_GOODS_PRICE"] / prev["AMT_CREDIT"],
    )
    prev.loc[np.isinf(prev["GOODS_PRICE_RATIO"]), "GOODS_PRICE_RATIO"] = (
        default_goods_ratio
    )

    prev["SIMPLE_INTERESTS_MISSING"] = (
        (prev["CNT_PAYMENT"] == 0)
        | prev["CNT_PAYMENT"].isnull()
        | prev["AMT_ANNUITY"].isnull()
        | prev["AMT_CREDIT"].isnull()
        | (prev["AMT_CREDIT"] == 0)
    ).astype("uint8")
    valid_mask = ~prev["SIMPLE_INTERESTS_MISSING"].astype(bool)
    if valid_mask.any():
        total_payment = (
            prev.loc[valid_mask, "AMT_ANNUITY"]
            * prev.loc[valid_mask, "CNT_PAYMENT"]
        )
        valid_interests = (
            total_payment / prev.loc[valid_mask, "AMT_CREDIT"] - 1
        ) / prev.loc[valid_mask, "CNT_PAYMENT"]
        valid_interests = valid_interests[np.isfinite(valid_interests)]
        default_interests = (
            valid_interests.median() if len(valid_interests) > 0 else 0.05
        )
    else:
        default_interests = 0.05
    total_payment = prev["AMT_ANNUITY"] * prev["CNT_PAYMENT"]
    prev["SIMPLE_INTERESTS"] = np.where(
        prev["SIMPLE_INTERESTS_MISSING"],
        default_interests,
        (total_payment / prev["AMT_CREDIT"] - 1) / prev["CNT_PAYMENT"],
    )
    prev.loc[np.isinf(prev["SIMPLE_INTERESTS"]), "SIMPLE_INTERESTS"] = (
        default_interests
    )

    prev["PREV_ANNUITY_APPL_RATIO_MISSING"] = (
        (prev["AMT_APPLICATION"] == 0)
        | prev["AMT_APPLICATION"].isnull()
        | prev["AMT_ANNUITY"].isnull()
    ).astype("uint8")
    valid_mask = ~prev["PREV_ANNUITY_APPL_RATIO_MISSING"].astype(bool)
    if valid_mask.any():
        valid_annuity_appl = (
            prev.loc[valid_mask, "AMT_ANNUITY"]
            / prev.loc[valid_mask, "AMT_APPLICATION"]
        )
        valid_annuity_appl = valid_annuity_appl[
            np.isfinite(valid_annuity_appl)
        ]
        default_annuity_appl = (
            valid_annuity_appl.median()
            if len(valid_annuity_appl) > 0
            else 0.05
        )
    else:
        default_annuity_appl = 0.05
    prev["PREV_ANNUITY_APPL_RATIO"] = np.where(
        prev["PREV_ANNUITY_APPL_RATIO_MISSING"],
        default_annuity_appl,
        prev["AMT_ANNUITY"] / prev["AMT_APPLICATION"],
    )
    prev.loc[
        np.isinf(prev["PREV_ANNUITY_APPL_RATIO"]), "PREV_ANNUITY_APPL_RATIO"
    ] = default_annuity_appl

    prev["PREV_GOODS_APPL_RATIO_MISSING"] = (
        (prev["AMT_APPLICATION"] == 0)
        | prev["AMT_APPLICATION"].isnull()
        | prev["AMT_GOODS_PRICE"].isnull()
    ).astype("uint8")
    valid_mask = ~prev["PREV_GOODS_APPL_RATIO_MISSING"].astype(bool)
    if valid_mask.any():
        valid_goods_appl = (
            prev.loc[valid_mask, "AMT_GOODS_PRICE"]
            / prev.loc[valid_mask, "AMT_APPLICATION"]
        )
        valid_goods_appl = valid_goods_appl[np.isfinite(valid_goods_appl)]
        default_goods_appl = (
            valid_goods_appl.median() if len(valid_goods_appl) > 0 else 1.0
        )
    else:
        default_goods_appl = 1.0
    prev["PREV_GOODS_APPL_RATIO"] = np.where(
        prev["PREV_GOODS_APPL_RATIO_MISSING"],
        default_goods_appl,
        prev["AMT_GOODS_PRICE"] / prev["AMT_APPLICATION"],
    )
    prev.loc[
        np.isinf(prev["PREV_GOODS_APPL_RATIO"]), "PREV_GOODS_APPL_RATIO"
    ] = default_goods_appl

    print("Creating temporal and behavioral features...")
    prev["DAYS_LAST_DUE_DIFF"] = (
        prev["DAYS_LAST_DUE_1ST_VERSION"] - prev["DAYS_LAST_DUE"]
    )
    prev["PREV_GOODS_DIFF"] = prev["AMT_APPLICATION"] - prev["AMT_GOODS_PRICE"]
    prev["DAYS_DECISION_ABS"] = abs(prev["DAYS_DECISION"])

    if "RATE_INTEREST_PRIMARY" in prev.columns:
        prev["RATE_INTEREST_PRIMARY"] = prev["RATE_INTEREST_PRIMARY"].fillna(
            prev.get("RATE_INTEREST_PRIVILEGED", 0)
        )
    elif "RATE_INTEREST_PRIVILEGED" in prev.columns:
        prev["RATE_INTEREST_PRIMARY"] = prev["RATE_INTEREST_PRIVILEGED"]
    else:
        prev["RATE_INTEREST_PRIMARY"] = 0

    prev["INTEREST_SHARE"] = (
        prev["AMT_ANNUITY"] * prev["CNT_PAYMENT"] - prev["AMT_CREDIT"]
    )

    if (
        "CODE_REJECT_REASON" in prev.columns
        and "NAME_CONTRACT_STATUS_Approved" in prev.columns
    ):
        approval_rate = (
            prev.groupby(["CODE_REJECT_REASON"])[
                "NAME_CONTRACT_STATUS_Approved"
            ]
            .mean()
            .to_dict()
        )
        prev["REJECT_REASON_APPROVAL_RATE"] = prev["CODE_REJECT_REASON"].map(
            approval_rate
        )
    else:
        prev["REJECT_REASON_APPROVAL_RATE"] = 0

    print("Processing comprehensive aggregations...")
    num_agg = {
        "AMT_ANNUITY": ["min", "max", "mean", "sum"],
        "AMT_APPLICATION": ["min", "max", "mean", "sum"],
        "AMT_CREDIT": ["min", "max", "mean", "sum"],
        "APP_CREDIT_PERC": ["min", "max", "mean", "var"],
        "AMT_DOWN_PAYMENT": ["min", "max", "mean", "sum"],
        "AMT_GOODS_PRICE": ["min", "max", "mean", "sum"],
        "HOUR_APPR_PROCESS_START": ["min", "max", "mean"],
        "RATE_DOWN_PAYMENT": ["min", "max", "mean"],
        "RATE_INTEREST_PRIMARY": ["min", "max", "mean"],
        "DAYS_DECISION": ["min", "max", "mean"],
        "CNT_PAYMENT": ["mean", "sum"],
        "SK_ID_PREV": ["nunique", "count"],
        "DAYS_TERMINATION": ["max", "mean"],
        "CREDIT_TO_ANNUITY_RATIO": ["mean", "max"],
        "APPLICATION_CREDIT_DIFF": ["min", "max", "mean", "sum"],
        "DOWN_PAYMENT_TO_CREDIT": ["mean", "max"],
        "GOODS_PRICE_RATIO": ["mean", "var"],
        "PREV_GOODS_DIFF": ["mean", "max", "sum"],
        "PREV_GOODS_APPL_RATIO": ["mean", "max"],
        "PREV_ANNUITY_APPL_RATIO": ["mean", "max"],
        "DAYS_LAST_DUE_DIFF": ["mean", "max", "sum"],
        "SIMPLE_INTERESTS": ["mean", "max"],
        "DAYS_DECISION_ABS": ["mean", "min"],
        "INTEREST_SHARE": ["mean", "sum"],
    }

    if "REJECT_REASON_APPROVAL_RATE" in prev.columns:
        num_agg["REJECT_REASON_APPROVAL_RATE"] = ["mean"]

    cat_agg = {col: ["mean"] for col in cat_cols}
    all_agg = {**num_agg, **cat_agg}

    prev_agg = prev.groupby("SK_ID_CURR").agg(all_agg).reset_index()
    prev_agg.columns = ["SK_ID_CURR"] + [
        f"PREV_{col[0]}_{col[1].upper()}" for col in prev_agg.columns[1:]
    ]

    print("Creating approved/refused segmentations...")
    approved_mask = (
        prev.get(
            "NAME_CONTRACT_STATUS_Approved",
            pd.Series(dtype=bool, index=prev.index),
        )
        == 1
    )
    if approved_mask.any():
        approved = prev[approved_mask]
        approved_agg = (
            approved.groupby("SK_ID_CURR")
            .agg(
                {
                    "AMT_CREDIT": ["sum", "mean", "max"],
                    "AMT_ANNUITY": ["sum", "mean"],
                    "RATE_INTEREST_PRIMARY": ["mean", "max"],
                    "CNT_PAYMENT": ["mean"],
                    "SIMPLE_INTERESTS": ["mean", "max"],
                    "SK_ID_PREV": ["count"],
                }
            )
            .reset_index()
        )
        approved_agg.columns = ["SK_ID_CURR"] + [
            f"APPROVED_{col[0]}_{col[1].upper()}"
            for col in approved_agg.columns[1:]
        ]
        prev_agg = prev_agg.merge(approved_agg, on="SK_ID_CURR", how="left")

    refused_mask = (
        prev.get(
            "NAME_CONTRACT_STATUS_Refused",
            pd.Series(dtype=bool, index=prev.index),
        )
        == 1
    )
    if refused_mask.any():
        refused = prev[refused_mask]
        refused_agg = (
            refused.groupby("SK_ID_CURR")
            .agg(
                {
                    "AMT_APPLICATION": ["sum", "mean", "max"],
                    "DAYS_DECISION": ["mean"],
                    "APPLICATION_CREDIT_DIFF": ["mean", "sum"],
                    "SK_ID_PREV": ["count"],
                }
            )
            .reset_index()
        )
        refused_agg.columns = ["SK_ID_CURR"] + [
            f"REFUSED_{col[0]}_{col[1].upper()}"
            for col in refused_agg.columns[1:]
        ]
        prev_agg = prev_agg.merge(refused_agg, on="SK_ID_CURR", how="left")

    prev_feature_names = [
        col for col in prev_agg.columns if col != "SK_ID_CURR"
    ]
    numeric_cols = [
        col
        for col in prev_feature_names
        if prev_agg[col].dtype in ["float64", "float32", "int64", "int32"]
    ]

    for col in numeric_cols:
        prev_agg.loc[np.isinf(prev_agg[col]), col] = 0
        prev_agg.loc[np.abs(prev_agg[col]) > 1e15, col] = 0

    inf_count = sum(np.isinf(prev_agg[col]).sum() for col in numeric_cols)
    nan_count = sum(prev_agg[col].isnull().sum() for col in prev_feature_names)
    overflow_count = sum(
        (np.abs(prev_agg[col]) > 1e10).sum() for col in numeric_cols
    )

    key_features = [
        "PREV_AMT_CREDIT_SUM",
        "PREV_APP_CREDIT_PERC_MEAN",
        "PREV_SIMPLE_INTERESTS_MEAN",
    ]
    feature_stats = []
    for feat in key_features:
        if feat in prev_agg.columns:
            valid_vals = prev_agg[feat][np.isfinite(prev_agg[feat])]
            if len(valid_vals) > 0:
                q25, q75 = np.percentile(valid_vals, [25, 75])
                outliers = len(
                    valid_vals[
                        (valid_vals < q25 - 1.5 * (q75 - q25))
                        | (valid_vals > q75 + 1.5 * (q75 - q25))
                    ]
                )
                feature_stats.append(
                    f"{feat.replace('PREV_', '')}: [{valid_vals.min():.2f}, {valid_vals.max():.2f}] | Outliers: {outliers}"
                )

    assert prev.shape[0] == initial_prev_rows
    assert inf_count == 0
    assert overflow_count == 0
    assert prev_agg.shape[0] > 0

    print("Merging previous application features to main datasets...")
    for dataset_name in ["application_train", "application_test"]:
        initial_cols = data[dataset_name].shape[1]
        initial_rows = data[dataset_name].shape[0]
        data[dataset_name] = data[dataset_name].merge(
            prev_agg, on="SK_ID_CURR", how="left"
        )
        new_features = data[dataset_name].shape[1] - initial_cols

        assert data[dataset_name].shape[0] == initial_rows

        print(
            f"{dataset_name}: +{new_features} previous application features | Shape: {data[dataset_name].shape}"
        )

    print(
        f"Previous Quality: INF={inf_count}, NaN={nan_count:,}, Overflow={overflow_count}"
    )
    print(f"Key stats: {' | '.join(feature_stats[:2])}")
    missing_flags = sum(1 for col in prev.columns if col.endswith("_MISSING"))
    print(
        f"Missing flags: {missing_flags} created | Feature distribution: mean={prev_agg[numeric_cols].mean().mean():.2f}"
    )
    print("Previous Application Features: COMPLETED")


def engineer_pos_cash_features(data):
    """Engineer POS CASH balance features with categorical encoding, payment behavior patterns, and completion analysis."""

    print("Engineering POS CASH Balance Features...")
    print("=" * 45)

    pos = data["POS_CASH_balance"].copy()
    initial_pos_rows = pos.shape[0]

    print("Creating categorical encodings and payment indicators...")
    pos = pd.get_dummies(pos, dummy_na=True, dtype=np.uint8)
    cat_cols = [col for col in pos.columns if pos[col].dtype == "uint8"]

    pos["LATE_PAYMENT"] = (pos["SK_DPD"] > 0).astype("uint8")
    pos["POS_IS_DPD"] = (pos["SK_DPD"] > 0).astype("uint8")
    pos["POS_IS_DPD_UNDER_120"] = (
        (pos["SK_DPD"] > 0) & (pos["SK_DPD"] < 120)
    ).astype("uint8")
    pos["POS_IS_DPD_OVER_120"] = (pos["SK_DPD"] >= 120).astype("uint8")
    pos["POS_IS_LATE"] = (pos["SK_DPD"] > 5).astype("uint8")

    print("Creating advanced payment behavior features...")
    pos["MONTHS_BALANCE_ABS"] = abs(pos["MONTHS_BALANCE"])

    pos["CNT_INSTALMENT_RATIO_MISSING"] = (
        (pos["CNT_INSTALMENT_FUTURE"] == 0)
        | pos["CNT_INSTALMENT_FUTURE"].isnull()
        | pos["CNT_INSTALMENT"].isnull()
    ).astype("uint8")
    valid_mask = ~pos["CNT_INSTALMENT_RATIO_MISSING"].astype(bool)
    if valid_mask.any():
        valid_inst_ratio = (
            pos.loc[valid_mask, "CNT_INSTALMENT"]
            / pos.loc[valid_mask, "CNT_INSTALMENT_FUTURE"]
        )
        valid_inst_ratio = valid_inst_ratio[np.isfinite(valid_inst_ratio)]
        default_inst_ratio = (
            valid_inst_ratio.median() if len(valid_inst_ratio) > 0 else 1.0
        )
    else:
        default_inst_ratio = 1.0
    pos["CNT_INSTALMENT_RATIO"] = np.where(
        pos["CNT_INSTALMENT_RATIO_MISSING"],
        default_inst_ratio,
        pos["CNT_INSTALMENT"] / pos["CNT_INSTALMENT_FUTURE"],
    )
    pos.loc[np.isinf(pos["CNT_INSTALMENT_RATIO"]), "CNT_INSTALMENT_RATIO"] = (
        default_inst_ratio
    )

    pos["SK_DPD_DEF_RATIO_MISSING"] = (
        pos["SK_DPD"].isnull() | pos["SK_DPD_DEF"].isnull()
    ).astype("uint8")
    valid_mask = ~pos["SK_DPD_DEF_RATIO_MISSING"].astype(bool)
    if valid_mask.any():
        valid_dpd_ratio = pos.loc[valid_mask, "SK_DPD_DEF"] / (
            pos.loc[valid_mask, "SK_DPD"] + 1
        )
        valid_dpd_ratio = valid_dpd_ratio[np.isfinite(valid_dpd_ratio)]
        default_dpd_ratio = (
            valid_dpd_ratio.median() if len(valid_dpd_ratio) > 0 else 0.0
        )
    else:
        default_dpd_ratio = 0.0
    pos["SK_DPD_DEF_RATIO"] = np.where(
        pos["SK_DPD_DEF_RATIO_MISSING"],
        default_dpd_ratio,
        pos["SK_DPD_DEF"] / (pos["SK_DPD"] + 1),
    )
    pos.loc[np.isinf(pos["SK_DPD_DEF_RATIO"]), "SK_DPD_DEF_RATIO"] = (
        default_dpd_ratio
    )

    pos["COMPLETION_RATIO_MISSING"] = (
        (pos["CNT_INSTALMENT"] == 0)
        | pos["CNT_INSTALMENT"].isnull()
        | pos["CNT_INSTALMENT_FUTURE"].isnull()
    ).astype("uint8")
    valid_mask = ~pos["COMPLETION_RATIO_MISSING"].astype(bool)
    if valid_mask.any():
        valid_completion = (
            pos.loc[valid_mask, "CNT_INSTALMENT"]
            - pos.loc[valid_mask, "CNT_INSTALMENT_FUTURE"]
        ) / pos.loc[valid_mask, "CNT_INSTALMENT"]
        valid_completion = valid_completion[np.isfinite(valid_completion)]
        default_completion = (
            valid_completion.median() if len(valid_completion) > 0 else 0.5
        )
    else:
        default_completion = 0.5
    pos["COMPLETION_RATIO"] = np.where(
        pos["COMPLETION_RATIO_MISSING"],
        default_completion,
        (pos["CNT_INSTALMENT"] - pos["CNT_INSTALMENT_FUTURE"])
        / pos["CNT_INSTALMENT"],
    )
    pos.loc[np.isinf(pos["COMPLETION_RATIO"]), "COMPLETION_RATIO"] = (
        default_completion
    )

    pos["REMAINING_INSTALMENTS_RATIO_MISSING"] = (
        (pos["CNT_INSTALMENT"] == 0)
        | pos["CNT_INSTALMENT"].isnull()
        | pos["CNT_INSTALMENT_FUTURE"].isnull()
    ).astype("uint8")
    valid_mask = ~pos["REMAINING_INSTALMENTS_RATIO_MISSING"].astype(bool)
    if valid_mask.any():
        valid_remaining = (
            pos.loc[valid_mask, "CNT_INSTALMENT_FUTURE"]
            / pos.loc[valid_mask, "CNT_INSTALMENT"]
        )
        valid_remaining = valid_remaining[np.isfinite(valid_remaining)]
        default_remaining = (
            valid_remaining.median() if len(valid_remaining) > 0 else 0.5
        )
    else:
        default_remaining = 0.5
    pos["REMAINING_INSTALMENTS_RATIO"] = np.where(
        pos["REMAINING_INSTALMENTS_RATIO_MISSING"],
        default_remaining,
        pos["CNT_INSTALMENT_FUTURE"] / pos["CNT_INSTALMENT"],
    )
    pos.loc[
        np.isinf(pos["REMAINING_INSTALMENTS_RATIO"]),
        "REMAINING_INSTALMENTS_RATIO",
    ] = default_remaining

    print("Processing comprehensive aggregations...")
    num_agg = {
        "MONTHS_BALANCE": ["max", "mean", "size", "min"],
        "SK_DPD": ["max", "mean", "sum", "var", "min"],
        "SK_DPD_DEF": ["max", "mean", "sum"],
        "SK_ID_PREV": ["nunique"],
        "CNT_INSTALMENT": ["min", "max", "mean", "sum"],
        "CNT_INSTALMENT_FUTURE": ["min", "max", "mean", "sum"],
        "LATE_PAYMENT": ["mean", "sum"],
        "POS_IS_DPD": ["mean", "sum"],
        "POS_IS_DPD_UNDER_120": ["mean", "sum"],
        "POS_IS_DPD_OVER_120": ["mean", "sum"],
        "POS_IS_LATE": ["mean", "sum"],
        "MONTHS_BALANCE_ABS": ["min", "max", "mean"],
        "CNT_INSTALMENT_RATIO": ["mean", "max", "var"],
        "SK_DPD_DEF_RATIO": ["mean", "max"],
        "COMPLETION_RATIO": ["mean", "max"],
        "REMAINING_INSTALMENTS_RATIO": ["mean", "sum"],
        "SK_ID_CURR": ["count"],
    }

    cat_agg = {col: ["mean"] for col in cat_cols}
    all_agg = {**num_agg, **cat_agg}

    pos_agg = pos.groupby("SK_ID_CURR").agg(all_agg).reset_index()
    pos_agg.columns = ["SK_ID_CURR"] + [
        f"POS_{col[0]}_{col[1].upper()}" for col in pos_agg.columns[1:]
    ]

    print("Creating contract-level completion analysis...")
    sort_pos = pos.sort_values(["SK_ID_PREV", "MONTHS_BALANCE"])
    gp = sort_pos.groupby("SK_ID_PREV")

    df_pos = pd.DataFrame(
        {
            "SK_ID_CURR": gp["SK_ID_CURR"].first(),
            "MONTHS_BALANCE_MAX": gp["MONTHS_BALANCE"].max(),
        }
    )

    completed_col = "NAME_CONTRACT_STATUS_Completed"
    if completed_col in pos.columns:
        df_pos["POS_LOAN_COMPLETED_MEAN"] = gp[completed_col].mean()
        cnt_first = gp["CNT_INSTALMENT"].first()
        cnt_last = gp["CNT_INSTALMENT"].last()
        df_pos["POS_COMPLETED_BEFORE_MEAN"] = cnt_first - cnt_last

        mask = (df_pos["POS_COMPLETED_BEFORE_MEAN"] > 0) & (
            df_pos["POS_LOAN_COMPLETED_MEAN"] > 0
        )
        df_pos["POS_COMPLETED_BEFORE_MEAN"] = mask.astype("uint8")
    else:
        df_pos["POS_LOAN_COMPLETED_MEAN"] = 0
        df_pos["POS_COMPLETED_BEFORE_MEAN"] = 0

    df_pos["POS_REMAINING_INSTALMENTS"] = gp["CNT_INSTALMENT_FUTURE"].last()

    df_pos["POS_REMAINING_INSTALMENTS_RATIO_MISSING"] = (
        (gp["CNT_INSTALMENT"].last() == 0)
        | gp["CNT_INSTALMENT"].last().isnull()
        | gp["CNT_INSTALMENT_FUTURE"].last().isnull()
    ).astype("uint8")
    valid_mask = ~df_pos["POS_REMAINING_INSTALMENTS_RATIO_MISSING"].astype(
        bool
    )
    if valid_mask.any():
        valid_remaining_final = (
            gp["CNT_INSTALMENT_FUTURE"].last() / gp["CNT_INSTALMENT"].last()
        )
        valid_remaining_final = valid_remaining_final[
            np.isfinite(valid_remaining_final)
        ]
        default_remaining_final = (
            valid_remaining_final.median()
            if len(valid_remaining_final) > 0
            else 0.5
        )
    else:
        default_remaining_final = 0.5
    df_pos["POS_REMAINING_INSTALMENTS_RATIO"] = np.where(
        df_pos["POS_REMAINING_INSTALMENTS_RATIO_MISSING"],
        default_remaining_final,
        gp["CNT_INSTALMENT_FUTURE"].last() / gp["CNT_INSTALMENT"].last(),
    )

    df_gp = (
        df_pos.groupby("SK_ID_CURR")
        .agg(
            {
                "POS_LOAN_COMPLETED_MEAN": "sum",
                "POS_COMPLETED_BEFORE_MEAN": "sum",
                "POS_REMAINING_INSTALMENTS": "sum",
                "POS_REMAINING_INSTALMENTS_RATIO": "sum",
            }
        )
        .reset_index()
    )

    pos_agg = pos_agg.merge(df_gp, on="SK_ID_CURR", how="left")

    print("Creating recent payment trend analysis...")
    pos["LATE_PAYMENT_SUM"] = pos.groupby("SK_ID_PREV")[
        "LATE_PAYMENT"
    ].transform("sum")

    last_month_idx = pos.groupby("SK_ID_PREV")["MONTHS_BALANCE"].idxmax()
    if len(last_month_idx) > 0:
        recent_apps = pos.loc[last_month_idx].groupby("SK_ID_CURR").tail(3)
        recent_mean = (
            recent_apps.groupby("SK_ID_CURR")["LATE_PAYMENT_SUM"]
            .mean()
            .reset_index()
        )
        recent_mean.columns = ["SK_ID_CURR", "POS_RECENT_LATE_PAYMENT_TREND"]
        pos_agg = pos_agg.merge(recent_mean, on="SK_ID_CURR", how="left")

    print("Creating active/completed contract segmentations...")
    active_pos = pos[
        pos.get("NAME_CONTRACT_STATUS_Active", pd.Series(dtype=bool)) == 1
    ]
    if len(active_pos) > 0:
        active_agg = (
            active_pos.groupby("SK_ID_CURR")
            .agg(
                {
                    "SK_DPD": ["mean", "max"],
                    "CNT_INSTALMENT_FUTURE": ["sum", "mean"],
                    "COMPLETION_RATIO": ["mean"],
                    "SK_ID_PREV": ["nunique"],
                }
            )
            .reset_index()
        )
        active_agg.columns = ["SK_ID_CURR"] + [
            f"POS_ACTIVE_{col[0]}_{col[1].upper()}"
            for col in active_agg.columns[1:]
        ]
        pos_agg = pos_agg.merge(active_agg, on="SK_ID_CURR", how="left")

    completed_pos = pos[
        pos.get("NAME_CONTRACT_STATUS_Completed", pd.Series(dtype=bool)) == 1
    ]
    if len(completed_pos) > 0:
        completed_agg = (
            completed_pos.groupby("SK_ID_CURR")
            .agg(
                {
                    "SK_DPD": ["mean", "max", "sum"],
                    "SK_DPD_DEF": ["mean", "sum"],
                    "CNT_INSTALMENT": ["sum", "mean"],
                    "SK_ID_PREV": ["nunique"],
                }
            )
            .reset_index()
        )
        completed_agg.columns = ["SK_ID_CURR"] + [
            f"POS_COMPLETED_{col[0]}_{col[1].upper()}"
            for col in completed_agg.columns[1:]
        ]
        pos_agg = pos_agg.merge(completed_agg, on="SK_ID_CURR", how="left")

    pos_feature_names = [col for col in pos_agg.columns if col != "SK_ID_CURR"]
    numeric_cols = [
        col
        for col in pos_feature_names
        if pos_agg[col].dtype in ["float64", "float32", "int64", "int32"]
    ]

    for col in numeric_cols:
        pos_agg.loc[np.isinf(pos_agg[col]), col] = 0
        pos_agg.loc[np.abs(pos_agg[col]) > 1e15, col] = 0

    inf_count = sum(np.isinf(pos_agg[col]).sum() for col in numeric_cols)
    nan_count = sum(pos_agg[col].isnull().sum() for col in pos_feature_names)
    overflow_count = sum(
        (np.abs(pos_agg[col]) > 1e10).sum() for col in numeric_cols
    )

    key_features = [
        "POS_SK_DPD_MAX",
        "POS_CNT_INSTALMENT_RATIO_MEAN",
        "POS_COMPLETION_RATIO_MEAN",
    ]
    feature_stats = []
    for feat in key_features:
        if feat in pos_agg.columns:
            valid_vals = pos_agg[feat][np.isfinite(pos_agg[feat])]
            if len(valid_vals) > 0:
                q25, q75 = np.percentile(valid_vals, [25, 75])
                outliers = len(
                    valid_vals[
                        (valid_vals < q25 - 1.5 * (q75 - q25))
                        | (valid_vals > q75 + 1.5 * (q75 - q25))
                    ]
                )
                feature_stats.append(
                    f"{feat.replace('POS_', '')}: [{valid_vals.min():.2f}, {valid_vals.max():.2f}] | Outliers: {outliers}"
                )

    assert pos.shape[0] == initial_pos_rows
    assert inf_count == 0
    assert overflow_count == 0
    assert pos_agg.shape[0] > 0

    print("Merging POS CASH features to main datasets...")
    for dataset_name in ["application_train", "application_test"]:
        initial_cols = data[dataset_name].shape[1]
        initial_rows = data[dataset_name].shape[0]
        data[dataset_name] = data[dataset_name].merge(
            pos_agg, on="SK_ID_CURR", how="left"
        )
        new_features = data[dataset_name].shape[1] - initial_cols

        assert data[dataset_name].shape[0] == initial_rows

        print(
            f"{dataset_name}: +{new_features} POS CASH features | Shape: {data[dataset_name].shape}"
        )

    print(
        f"POS Quality: INF={inf_count}, NaN={nan_count:,}, Overflow={overflow_count}"
    )
    print(f"Key stats: {' | '.join(feature_stats[:2])}")
    missing_flags = sum(1 for col in pos.columns if col.endswith("_MISSING"))
    print(
        f"Missing flags: {missing_flags} created | Feature distribution: mean={pos_agg[numeric_cols].mean().mean():.2f}"
    )
    print("POS CASH Balance Features: COMPLETED")


def engineer_installments_features(data):
    """Engineer installments payments features with advanced payment behavior analysis, temporal deterioration patterns, and risk stratification."""

    print("Engineering Installments Payments Features...")
    print("=" * 47)

    ins = data["installments_payments"].copy()
    initial_rows = len(ins)

    print("Creating categorical encodings...")
    ins = pd.get_dummies(ins, dummy_na=True, dtype=np.uint8)
    cat_cols = [col for col in ins.columns if ins[col].dtype == "uint8"]

    print("Creating payment behavior indicators...")
    ins["AMT_PAYMENT_GROUPED"] = ins.groupby(
        ["SK_ID_PREV", "NUM_INSTALMENT_NUMBER"]
    )["AMT_PAYMENT"].transform("sum")

    mask_payment = (ins["AMT_INSTALMENT"] > 0) & (
        ~ins["AMT_INSTALMENT"].isna()
    )
    ins["PAYMENT_PERC_MISSING"] = (~mask_payment).astype(np.uint8)
    default_payment_perc = (
        ins.loc[mask_payment, "AMT_PAYMENT"].median()
        / ins.loc[mask_payment, "AMT_INSTALMENT"].median()
    )
    ins["PAYMENT_PERC"] = np.where(
        mask_payment,
        ins["AMT_PAYMENT"] / ins["AMT_INSTALMENT"],
        default_payment_perc,
    )

    ins["PAYMENT_DIFF"] = ins["AMT_INSTALMENT"] - ins["AMT_PAYMENT"]
    ins["PAYMENT_DIFF_PERC"] = np.where(
        mask_payment, ins["PAYMENT_DIFF"] / ins["AMT_INSTALMENT"], 0
    )

    mask_grouped = (ins["AMT_PAYMENT_GROUPED"] > 0) & (
        ~ins["AMT_PAYMENT_GROUPED"].isna()
    )
    ins["PAYMENT_RATIO_MISSING"] = (~mask_grouped).astype(np.uint8)
    default_payment_ratio = (
        ins.loc[mask_grouped, "AMT_INSTALMENT"].median()
        / ins.loc[mask_grouped, "AMT_PAYMENT_GROUPED"].median()
    )
    ins["PAYMENT_RATIO"] = np.where(
        mask_grouped,
        ins["AMT_INSTALMENT"] / ins["AMT_PAYMENT_GROUPED"],
        default_payment_ratio,
    )

    ins["PAID_OVER_AMOUNT"] = ins["AMT_PAYMENT"] - ins["AMT_INSTALMENT"]
    ins["PAID_OVER"] = (ins["PAID_OVER_AMOUNT"] > 0).astype(np.uint8)

    ins["DPD_diff"] = ins["DAYS_ENTRY_PAYMENT"] - ins["DAYS_INSTALMENT"]
    ins["DBD_diff"] = ins["DAYS_INSTALMENT"] - ins["DAYS_ENTRY_PAYMENT"]
    ins["DPD"] = np.maximum(ins["DPD_diff"], 0)
    ins["DBD"] = np.maximum(ins["DBD_diff"], 0)
    ins["DPD_ABS"] = abs(ins["DPD_diff"])

    ins["LATE_PAYMENT"] = (ins["DBD"] > 0).astype(np.uint8)
    ins["IS_EARLY_PAYMENT"] = (ins["DPD_diff"] < -5).astype(np.uint8)
    ins["IS_UNDERPAYMENT"] = (ins["PAYMENT_PERC"] < 0.95).astype(np.uint8)
    ins["IS_OVERPAYMENT"] = (ins["PAYMENT_PERC"] > 1.05).astype(np.uint8)
    ins["IS_EXACT_PAYMENT"] = (
        (ins["PAYMENT_PERC"] >= 0.95) & (ins["PAYMENT_PERC"] <= 1.05)
    ).astype(np.uint8)

    ins["DPD_7"] = (ins["DPD"] >= 7).astype(np.uint8)
    ins["DPD_15"] = (ins["DPD"] >= 15).astype(np.uint8)
    ins["IS_LATE_30"] = (ins["DPD"] > 30).astype(np.uint8)
    ins["IS_LATE_60"] = (ins["DPD"] > 60).astype(np.uint8)
    ins["IS_LATE_90"] = (ins["DPD"] > 90).astype(np.uint8)
    ins["INS_IS_DPD_UNDER_120"] = (
        (ins["DPD"] > 0) & (ins["DPD"] < 120)
    ).astype(np.uint8)
    ins["INS_IS_DPD_OVER_120"] = (ins["DPD"] >= 120).astype(np.uint8)

    ins["IS_SIGNIFICANT_UNDER"] = (ins["PAYMENT_PERC"] < 0.8).astype(np.uint8)
    ins["IS_MAJOR_OVER"] = (ins["PAYMENT_PERC"] > 1.2).astype(np.uint8)
    ins["SIGNIFICANT_LATE_PAYMENT"] = (
        (ins["LATE_PAYMENT"] == 1) & (ins["PAYMENT_PERC"] > 0.05)
    ).astype(np.uint8)

    print("Creating payment quality and stress scores...")
    ins["PAYMENT_STRESS"] = (
        ins["DPD_7"] * 1
        + ins["DPD_15"] * 2
        + ins["IS_LATE_30"] * 4
        + ins["IS_LATE_60"] * 6
        + ins["INS_IS_DPD_OVER_120"] * 10
        + ins["IS_SIGNIFICANT_UNDER"] * 3
    )

    ins["PAYMENT_QUALITY"] = (
        ins["IS_EXACT_PAYMENT"] * 3
        + ins["IS_EARLY_PAYMENT"] * 2
        + ins["IS_OVERPAYMENT"] * 1
        - ins["PAYMENT_STRESS"]
    )

    print("Creating temporal deterioration analysis...")
    ins_sorted = ins.sort_values(
        ["SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_NUMBER"]
    ).reset_index(drop=True)

    ins_sorted["PAYMENT_TREND"] = (
        ins_sorted.groupby(["SK_ID_CURR", "SK_ID_PREV"])["PAYMENT_PERC"]
        .pct_change()
        .fillna(0)
    )
    ins_sorted["DPD_TREND"] = (
        ins_sorted.groupby(["SK_ID_CURR", "SK_ID_PREV"])["DPD"]
        .diff()
        .fillna(0)
    )
    ins_sorted["STRESS_TREND"] = (
        ins_sorted.groupby(["SK_ID_CURR", "SK_ID_PREV"])["PAYMENT_STRESS"]
        .diff()
        .fillna(0)
    )

    trend_mapping = ins_sorted[
        ["PAYMENT_TREND", "DPD_TREND", "STRESS_TREND"]
    ].reset_index()
    ins = ins.reset_index(drop=True)
    ins = pd.concat(
        [ins, trend_mapping[["PAYMENT_TREND", "DPD_TREND", "STRESS_TREND"]]],
        axis=1,
    )

    numeric_cols = ins.select_dtypes(include=[np.number]).columns.tolist()
    inf_mask = np.isinf(ins[numeric_cols])
    overflow_mask = ins[numeric_cols] > 1e15
    ins.loc[:, numeric_cols] = ins[numeric_cols].mask(
        inf_mask | overflow_mask, 0
    )

    print("Processing comprehensive aggregations...")
    main_agg = {
        "NUM_INSTALMENT_VERSION": ["nunique"],
        "NUM_INSTALMENT_NUMBER": ["max", "mean", "count"],
        "DAYS_INSTALMENT": ["min", "max", "mean", "sum"],
        "DAYS_ENTRY_PAYMENT": ["min", "max", "mean", "sum"],
        "AMT_INSTALMENT": ["min", "max", "mean", "sum", "std"],
        "AMT_PAYMENT": ["min", "max", "mean", "sum"],
        "AMT_PAYMENT_GROUPED": ["mean", "max"],
        "PAYMENT_PERC": ["min", "max", "mean", "std", "sum", "var"],
        "PAYMENT_DIFF": ["min", "max", "mean", "sum", "std", "var"],
        "PAYMENT_DIFF_PERC": ["min", "max", "mean", "std"],
        "PAYMENT_RATIO": ["mean", "max"],
        "PAID_OVER_AMOUNT": ["mean", "sum"],
        "PAID_OVER": ["mean"],
        "DPD_diff": ["mean", "min", "max"],
        "DBD_diff": ["mean", "min", "max"],
        "DPD": ["min", "max", "mean", "sum", "std", "var"],
        "DBD": ["min", "max", "mean", "sum", "var"],
        "DPD_ABS": ["max", "mean", "sum", "std"],
        "LATE_PAYMENT": ["mean", "sum"],
        "IS_EARLY_PAYMENT": ["mean", "sum"],
        "IS_UNDERPAYMENT": ["mean", "sum"],
        "IS_OVERPAYMENT": ["mean", "sum"],
        "IS_EXACT_PAYMENT": ["mean", "sum"],
        "DPD_7": ["mean"],
        "DPD_15": ["mean"],
        "IS_LATE_30": ["mean", "sum"],
        "IS_LATE_60": ["mean", "sum"],
        "IS_LATE_90": ["mean", "sum"],
        "INS_IS_DPD_UNDER_120": ["mean", "sum"],
        "INS_IS_DPD_OVER_120": ["mean", "sum"],
        "IS_SIGNIFICANT_UNDER": ["mean", "sum"],
        "IS_MAJOR_OVER": ["mean", "sum"],
        "SIGNIFICANT_LATE_PAYMENT": ["mean", "sum"],
        "PAYMENT_STRESS": ["mean", "max", "sum", "std"],
        "PAYMENT_QUALITY": ["mean", "min", "std"],
        "PAYMENT_TREND": ["mean", "std"],
        "DPD_TREND": ["mean", "max", "std"],
        "STRESS_TREND": ["mean", "max", "sum"],
        "SK_ID_PREV": ["nunique", "count", "size"],
    }

    main_agg.update({col: ["mean"] for col in cat_cols})

    ins_agg = ins.groupby("SK_ID_CURR").agg(main_agg).reset_index()
    ins_agg.columns = ["SK_ID_CURR"] + [
        f"INS_{col[0]}_{col[1].upper()}" for col in ins_agg.columns[1:]
    ]

    agg_numeric_cols = ins_agg.select_dtypes(
        include=[np.number]
    ).columns.tolist()
    agg_inf_mask = np.isinf(ins_agg[agg_numeric_cols])
    agg_overflow_mask = ins_agg[agg_numeric_cols] > 1e15
    ins_agg.loc[:, agg_numeric_cols] = ins_agg[agg_numeric_cols].mask(
        agg_inf_mask | agg_overflow_mask, 0
    )

    print("Creating recent payment behavior analysis (D365)...")
    ins_recent = ins[ins["DAYS_ENTRY_PAYMENT"] >= -365]
    if len(ins_recent) > 0:
        recent_agg = {
            "SK_ID_CURR": ["count"],
            "NUM_INSTALMENT_VERSION": ["nunique"],
            "DAYS_ENTRY_PAYMENT": ["mean", "max", "sum"],
            "DAYS_INSTALMENT": ["mean", "max", "sum"],
            "AMT_INSTALMENT": ["mean", "max", "sum"],
            "AMT_PAYMENT": ["mean", "max", "sum"],
            "PAYMENT_DIFF": ["mean", "min", "max", "sum"],
            "PAYMENT_PERC": ["mean", "max"],
            "DPD_diff": ["mean", "min", "max"],
            "DPD": ["mean", "sum"],
            "INS_IS_DPD_UNDER_120": ["mean", "sum"],
            "INS_IS_DPD_OVER_120": ["mean", "sum"],
        }

        ins_d365_agg = (
            ins_recent.groupby("SK_ID_CURR").agg(recent_agg).reset_index()
        )
        ins_d365_agg.columns = ["SK_ID_CURR"] + [
            f"INS_D365_{col[0]}_{col[1].upper()}"
            for col in ins_d365_agg.columns[1:]
        ]

        d365_numeric_cols = ins_d365_agg.select_dtypes(
            include=[np.number]
        ).columns.tolist()
        d365_inf_mask = np.isinf(ins_d365_agg[d365_numeric_cols])
        d365_overflow_mask = ins_d365_agg[d365_numeric_cols] > 1e15
        ins_d365_agg.loc[:, d365_numeric_cols] = ins_d365_agg[
            d365_numeric_cols
        ].mask(d365_inf_mask | d365_overflow_mask, 0)

        ins_agg = ins_agg.merge(ins_d365_agg, on="SK_ID_CURR", how="left")

    print("Creating contract-level deterioration patterns...")
    contract_patterns = (
        ins_sorted.groupby(["SK_ID_CURR", "SK_ID_PREV"])
        .agg(
            {
                "LATE_PAYMENT": "mean",
                "IS_LATE_30": "mean",
                "PAYMENT_PERC": ["mean", "min", "std"],
                "DPD": ["mean", "max"],
                "PAYMENT_STRESS": ["mean", "max"],
                "NUM_INSTALMENT_NUMBER": "count",
                "PAYMENT_TREND": ["mean", "sum"],
                "DPD_TREND": ["mean", "max"],
            }
        )
        .reset_index()
    )

    contract_patterns.columns = ["SK_ID_CURR", "SK_ID_PREV"] + [
        f"CONTRACT_{col[0]}_{col[1].upper()}"
        if col[1]
        else f"CONTRACT_{col[0]}"
        for col in contract_patterns.columns[2:]
    ]

    contract_numeric_cols = contract_patterns.select_dtypes(
        include=[np.number]
    ).columns.tolist()
    contract_inf_mask = np.isinf(contract_patterns[contract_numeric_cols])
    contract_overflow_mask = contract_patterns[contract_numeric_cols] > 1e15
    contract_patterns.loc[:, contract_numeric_cols] = contract_patterns[
        contract_numeric_cols
    ].mask(contract_inf_mask | contract_overflow_mask, 0)

    contract_agg = (
        contract_patterns.groupby("SK_ID_CURR")
        .agg(
            {
                col: ["mean", "max", "std"]
                if "MEAN" in col
                or "MIN" in col
                or "MAX" in col
                or "SUM" in col
                else ["mean", "max"]
                for col in contract_patterns.columns[2:]
            }
        )
        .reset_index()
    )
    contract_agg.columns = ["SK_ID_CURR"] + [
        f"INS_CONTRACT_{col[0]}_{col[1].upper()}"
        for col in contract_agg.columns[1:]
    ]

    contract_agg_numeric_cols = contract_agg.select_dtypes(
        include=[np.number]
    ).columns.tolist()
    contract_agg_inf_mask = np.isinf(contract_agg[contract_agg_numeric_cols])
    contract_agg_overflow_mask = contract_agg[contract_agg_numeric_cols] > 1e15
    contract_agg.loc[:, contract_agg_numeric_cols] = contract_agg[
        contract_agg_numeric_cols
    ].mask(contract_agg_inf_mask | contract_agg_overflow_mask, 0)

    ins_agg = ins_agg.merge(contract_agg, on="SK_ID_CURR", how="left")

    print("Creating high-risk payment segmentations...")
    high_risk = ins[ins["PAYMENT_STRESS"] >= 4]
    if len(high_risk) > 0:
        risk_agg = (
            high_risk.groupby("SK_ID_CURR")
            .agg(
                {
                    "DPD": ["mean", "max", "count"],
                    "PAYMENT_PERC": ["mean", "min"],
                    "AMT_PAYMENT": ["sum"],
                    "PAYMENT_STRESS": ["mean", "sum"],
                    "SK_ID_PREV": ["nunique"],
                }
            )
            .reset_index()
        )
        risk_agg.columns = ["SK_ID_CURR"] + [
            f"INS_HIGH_RISK_{col[0]}_{col[1].upper()}"
            for col in risk_agg.columns[1:]
        ]

        risk_numeric_cols = risk_agg.select_dtypes(
            include=[np.number]
        ).columns.tolist()
        risk_inf_mask = np.isinf(risk_agg[risk_numeric_cols])
        risk_overflow_mask = risk_agg[risk_numeric_cols] > 1e15
        risk_agg.loc[:, risk_numeric_cols] = risk_agg[risk_numeric_cols].mask(
            risk_inf_mask | risk_overflow_mask, 0
        )

        ins_agg = ins_agg.merge(risk_agg, on="SK_ID_CURR", how="left")

    severely_problematic = ins[ins["IS_LATE_60"] == 1]
    if len(severely_problematic) > 0:
        severe_agg = (
            severely_problematic.groupby("SK_ID_CURR")
            .agg(
                {
                    "DPD": ["mean", "max"],
                    "PAYMENT_PERC": ["mean"],
                    "SK_ID_PREV": ["nunique", "count"],
                }
            )
            .reset_index()
        )
        severe_agg.columns = ["SK_ID_CURR"] + [
            f"INS_SEVERE_{col[0]}_{col[1].upper()}"
            for col in severe_agg.columns[1:]
        ]

        severe_numeric_cols = severe_agg.select_dtypes(
            include=[np.number]
        ).columns.tolist()
        severe_inf_mask = np.isinf(severe_agg[severe_numeric_cols])
        severe_overflow_mask = severe_agg[severe_numeric_cols] > 1e15
        severe_agg.loc[:, severe_numeric_cols] = severe_agg[
            severe_numeric_cols
        ].mask(severe_inf_mask | severe_overflow_mask, 0)

        ins_agg = ins_agg.merge(severe_agg, on="SK_ID_CURR", how="left")

    print("Creating payment consistency metrics...")
    consistency_metrics = (
        ins.groupby("SK_ID_CURR")
        .agg(
            {
                "PAYMENT_PERC": lambda x: (x >= 0.95).sum() / len(x),
                "DPD": lambda x: (x <= 5).sum() / len(x),
                "LATE_PAYMENT": lambda x: 1 - x.mean() if len(x) > 5 else 0.5,
            }
        )
        .reset_index()
    )
    consistency_metrics.columns = [
        "SK_ID_CURR",
        "INS_PAYMENT_CONSISTENCY",
        "INS_TIMING_CONSISTENCY",
        "INS_OVERALL_RELIABILITY",
    ]

    consistency_numeric_cols = consistency_metrics.select_dtypes(
        include=[np.number]
    ).columns.tolist()
    consistency_inf_mask = np.isinf(
        consistency_metrics[consistency_numeric_cols]
    )
    consistency_overflow_mask = (
        consistency_metrics[consistency_numeric_cols] > 1e15
    )
    consistency_metrics.loc[:, consistency_numeric_cols] = consistency_metrics[
        consistency_numeric_cols
    ].mask(consistency_inf_mask | consistency_overflow_mask, 0)

    ins_agg = ins_agg.merge(consistency_metrics, on="SK_ID_CURR", how="left")

    final_numeric_cols = ins_agg.select_dtypes(
        include=[np.number]
    ).columns.tolist()
    final_nan_count = ins_agg[final_numeric_cols].isna().sum().sum()
    final_inf_count = np.isinf(ins_agg[final_numeric_cols]).sum().sum()
    final_overflow_count = (ins_agg[final_numeric_cols] > 1e15).sum().sum()

    print(f"Data Quality Check - Initial Rows: {initial_rows:,}")
    print(f"Final Features: {len(ins_agg.columns) - 1}, Missing Flags: 2")
    print(
        f"NaN: {final_nan_count}, INF: {final_inf_count}, Overflow: {final_overflow_count}"
    )

    outlier_cols = (
        ins_agg[final_numeric_cols].select_dtypes(include=[np.number]).columns
    )
    for col in outlier_cols[:3]:
        q1, q3 = ins_agg[col].quantile([0.25, 0.75])
        iqr_outliers = (
            (ins_agg[col] < (q1 - 1.5 * (q3 - q1)))
            | (ins_agg[col] > (q3 + 1.5 * (q3 - q1)))
        ).sum()
        print(
            f"{col}: min={ins_agg[col].min():.2f}, max={ins_agg[col].max():.2f}, outliers_iqr={iqr_outliers}"
        )

    print("Merging installments features to main datasets...")
    for dataset_name in ["application_train", "application_test"]:
        initial_shape = data[dataset_name].shape
        data[dataset_name] = data[dataset_name].merge(
            ins_agg, on="SK_ID_CURR", how="left"
        )
        new_features = data[dataset_name].shape[1] - initial_shape[1]
        print(
            f"{dataset_name}: Shape {initial_shape} -> {data[dataset_name].shape}, +{new_features} features"
        )
        if data[dataset_name].shape[0] != initial_shape[0]:
            print(
                f"WARNING: Row count changed from {initial_shape[0]} to {data[dataset_name].shape[0]}"
            )

    print("Installments Payments Features: COMPLETED")


def engineer_credit_card_features(data):
    """Engineer comprehensive credit card balance features with advanced behavioral patterns and risk indicators."""

    print("Engineering Credit Card Balance Features...")
    print("=" * 45)

    cc = data["credit_card_balance"].copy()
    initial_rows = len(cc)

    print("Creating categorical encodings and payment indicators...")
    cc = pd.get_dummies(cc, dummy_na=True, dtype=np.uint8)

    print("Creating advanced credit utilization features...")
    mask_limit_use = (cc["AMT_CREDIT_LIMIT_ACTUAL"] > 0) & (
        ~cc["AMT_CREDIT_LIMIT_ACTUAL"].isna()
    )
    cc["CC_LIMIT_USE_MISSING"] = (~mask_limit_use).astype(np.uint8)
    default_limit_use = (
        cc.loc[mask_limit_use, "AMT_BALANCE"].median()
        / cc.loc[mask_limit_use, "AMT_CREDIT_LIMIT_ACTUAL"].median()
    )
    cc["CC_LIMIT_USE"] = np.where(
        mask_limit_use,
        cc["AMT_BALANCE"] / cc["AMT_CREDIT_LIMIT_ACTUAL"],
        default_limit_use,
    )

    mask_payment_min = (cc["AMT_INST_MIN_REGULARITY"] > 0) & (
        ~cc["AMT_INST_MIN_REGULARITY"].isna()
    )
    cc["CC_PAYMENT_MIN_RATIO_MISSING"] = (~mask_payment_min).astype(np.uint8)
    default_payment_min = (
        cc.loc[mask_payment_min, "AMT_PAYMENT_CURRENT"].median()
        / cc.loc[mask_payment_min, "AMT_INST_MIN_REGULARITY"].median()
    )
    cc["CC_PAYMENT_MIN_RATIO"] = np.where(
        mask_payment_min,
        cc["AMT_PAYMENT_CURRENT"] / cc["AMT_INST_MIN_REGULARITY"],
        default_payment_min,
    )

    mask_payment_total = (cc["AMT_TOTAL_RECEIVABLE"] > 0) & (
        ~cc["AMT_TOTAL_RECEIVABLE"].isna()
    )
    cc["CC_PAYMENT_TOTAL_RATIO_MISSING"] = (~mask_payment_total).astype(
        np.uint8
    )
    default_payment_total = (
        cc.loc[mask_payment_total, "AMT_PAYMENT_TOTAL_CURRENT"].median()
        / cc.loc[mask_payment_total, "AMT_TOTAL_RECEIVABLE"].median()
    )
    cc["CC_PAYMENT_TOTAL_RATIO"] = np.where(
        mask_payment_total,
        cc["AMT_PAYMENT_TOTAL_CURRENT"] / cc["AMT_TOTAL_RECEIVABLE"],
        default_payment_total,
    )

    cc["CC_BALANCE_LIMIT_RATIO"] = np.where(
        mask_limit_use,
        cc["AMT_BALANCE"] / cc["AMT_CREDIT_LIMIT_ACTUAL"],
        default_limit_use,
    )

    mask_receivable_balance = (cc["AMT_BALANCE"] > 0) & (
        ~cc["AMT_BALANCE"].isna()
    )
    cc["CC_RECEIVABLE_BALANCE_RATIO_MISSING"] = (
        ~mask_receivable_balance
    ).astype(np.uint8)
    default_receivable_balance = (
        cc.loc[mask_receivable_balance, "AMT_TOTAL_RECEIVABLE"].median()
        / cc.loc[mask_receivable_balance, "AMT_BALANCE"].median()
    )
    cc["CC_RECEIVABLE_BALANCE_RATIO"] = np.where(
        mask_receivable_balance,
        cc["AMT_TOTAL_RECEIVABLE"] / cc["AMT_BALANCE"],
        default_receivable_balance,
    )

    print("Creating drawing behavior and cash advance patterns...")
    cc["CC_ATM_LIMIT_RATIO"] = np.where(
        mask_limit_use,
        cc["AMT_DRAWINGS_ATM_CURRENT"] / cc["AMT_CREDIT_LIMIT_ACTUAL"],
        0,
    )
    cc["CC_POS_LIMIT_RATIO"] = np.where(
        mask_limit_use,
        cc["AMT_DRAWINGS_POS_CURRENT"] / cc["AMT_CREDIT_LIMIT_ACTUAL"],
        0,
    )
    cc["CC_TOTAL_DRAWINGS_RATIO"] = np.where(
        mask_limit_use,
        cc["AMT_DRAWINGS_CURRENT"] / cc["AMT_CREDIT_LIMIT_ACTUAL"],
        0,
    )

    mask_drawings = (cc["AMT_DRAWINGS_CURRENT"] > 0) & (
        ~cc["AMT_DRAWINGS_CURRENT"].isna()
    )
    cc["CC_ATM_TO_TOTAL_DRAWINGS_MISSING"] = (~mask_drawings).astype(np.uint8)
    default_atm_total = (
        cc.loc[mask_drawings, "AMT_DRAWINGS_ATM_CURRENT"].median()
        / cc.loc[mask_drawings, "AMT_DRAWINGS_CURRENT"].median()
    )
    cc["CC_ATM_TO_TOTAL_DRAWINGS"] = np.where(
        mask_drawings,
        cc["AMT_DRAWINGS_ATM_CURRENT"] / cc["AMT_DRAWINGS_CURRENT"],
        default_atm_total,
    )

    cc["CC_CASH_ADVANCE_INTENSITY"] = (
        cc["CNT_DRAWINGS_ATM_CURRENT"] * cc["AMT_DRAWINGS_ATM_CURRENT"]
    )

    print("Creating payment stress and delinquency indicators...")
    cc["CC_LATE_PAYMENT"] = (cc["SK_DPD"] > 0).astype(np.uint8)
    cc["CC_CRITICAL_DPD"] = (cc["SK_DPD"] >= 60).astype(np.uint8)
    cc["CC_CHRONIC_DPD"] = (cc["SK_DPD"] >= 120).astype(np.uint8)
    cc["CC_DPD_MODERATE"] = ((cc["SK_DPD"] > 0) & (cc["SK_DPD"] < 60)).astype(
        np.uint8
    )
    cc["CC_DPD_SEVERITY"] = np.where(
        cc["SK_DPD"] == 0,
        0,
        np.where(
            cc["SK_DPD"] <= 30,
            1,
            np.where(
                cc["SK_DPD"] <= 60, 2, np.where(cc["SK_DPD"] <= 120, 3, 4)
            ),
        ),
    )

    print("Creating payment behavior quality scores...")
    cc["CC_PAYMENT_QUALITY"] = np.where(
        cc["AMT_PAYMENT_CURRENT"] >= cc["AMT_INST_MIN_REGULARITY"],
        2,
        np.where(cc["AMT_PAYMENT_CURRENT"] > 0, 1, 0),
    )
    cc["CC_FULL_PAYMENT"] = (
        cc["AMT_PAYMENT_TOTAL_CURRENT"] >= cc["AMT_TOTAL_RECEIVABLE"]
    ).astype(np.uint8)
    cc["CC_MINIMUM_PAYMENT"] = (
        cc["AMT_PAYMENT_CURRENT"] < cc["AMT_INST_MIN_REGULARITY"]
    ).astype(np.uint8)

    numeric_cols = cc.select_dtypes(include=[np.number]).columns.tolist()
    inf_mask = np.isinf(cc[numeric_cols])
    overflow_mask = cc[numeric_cols] > 1e15
    cc.loc[:, numeric_cols] = cc[numeric_cols].mask(
        inf_mask | overflow_mask, 0
    )

    print("Processing comprehensive aggregations...")
    agg_dict = {
        "AMT_BALANCE": ["mean", "max", "min", "std"],
        "AMT_CREDIT_LIMIT_ACTUAL": ["mean", "max", "min"],
        "AMT_DRAWINGS_ATM_CURRENT": ["mean", "max", "sum", "std"],
        "AMT_DRAWINGS_CURRENT": ["mean", "max", "sum", "std"],
        "AMT_DRAWINGS_POS_CURRENT": ["mean", "max", "sum"],
        "AMT_INST_MIN_REGULARITY": ["mean", "max", "min"],
        "AMT_PAYMENT_CURRENT": ["mean", "max", "sum", "std"],
        "AMT_PAYMENT_TOTAL_CURRENT": ["mean", "max", "sum"],
        "AMT_TOTAL_RECEIVABLE": ["mean", "max", "min", "std"],
        "CNT_DRAWINGS_ATM_CURRENT": ["mean", "max", "sum"],
        "CNT_DRAWINGS_CURRENT": ["mean", "max", "sum"],
        "CNT_DRAWINGS_POS_CURRENT": ["mean", "max", "sum"],
        "SK_DPD": ["mean", "max", "sum", "std"],
        "SK_DPD_DEF": ["mean", "max", "sum"],
        "CC_LIMIT_USE": ["mean", "max", "min", "std"],
        "CC_PAYMENT_MIN_RATIO": ["mean", "max", "min", "std"],
        "CC_PAYMENT_TOTAL_RATIO": ["mean", "max", "std"],
        "CC_ATM_LIMIT_RATIO": ["mean", "max", "sum"],
        "CC_TOTAL_DRAWINGS_RATIO": ["mean", "max", "std"],
        "CC_CASH_ADVANCE_INTENSITY": ["mean", "max", "sum"],
        "CC_LATE_PAYMENT": ["mean", "sum"],
        "CC_CRITICAL_DPD": ["mean", "sum"],
        "CC_CHRONIC_DPD": ["mean", "sum"],
        "CC_DPD_SEVERITY": ["mean", "max"],
        "CC_PAYMENT_QUALITY": ["mean", "min"],
        "CC_FULL_PAYMENT": ["mean", "sum"],
        "CC_MINIMUM_PAYMENT": ["mean", "sum"],
    }

    cc_agg = cc.groupby("SK_ID_CURR").agg(agg_dict)
    cc_agg.columns = ["CC_" + "_".join(col) for col in cc_agg.columns]
    cc_agg["CC_COUNT"] = cc.groupby("SK_ID_CURR").size()

    agg_numeric_cols = cc_agg.select_dtypes(
        include=[np.number]
    ).columns.tolist()
    agg_inf_mask = np.isinf(cc_agg[agg_numeric_cols])
    agg_overflow_mask = cc_agg[agg_numeric_cols] > 1e15
    cc_agg.loc[:, agg_numeric_cols] = cc_agg[agg_numeric_cols].mask(
        agg_inf_mask | agg_overflow_mask, 0
    )

    print("Creating most recent balance analysis...")
    last_ids = cc.groupby("SK_ID_PREV")["MONTHS_BALANCE"].idxmax()
    cc_last = cc.loc[last_ids]
    cc_last_agg = cc_last.groupby("SK_ID_CURR").agg(
        {
            "AMT_BALANCE": ["mean", "max"],
            "CC_LIMIT_USE": ["mean", "max"],
            "CC_LATE_PAYMENT": ["mean", "sum"],
            "CC_DPD_SEVERITY": ["mean", "max"],
        }
    )
    cc_last_agg.columns = [
        "CC_LAST_" + "_".join(col) for col in cc_last_agg.columns
    ]

    last_numeric_cols = cc_last_agg.select_dtypes(
        include=[np.number]
    ).columns.tolist()
    last_inf_mask = np.isinf(cc_last_agg[last_numeric_cols])
    last_overflow_mask = cc_last_agg[last_numeric_cols] > 1e15
    cc_last_agg.loc[:, last_numeric_cols] = cc_last_agg[
        last_numeric_cols
    ].mask(last_inf_mask | last_overflow_mask, 0)

    cc_agg = cc_agg.merge(
        cc_last_agg, left_index=True, right_index=True, how="left"
    )

    print("Creating temporal behavior analysis (D365/D180/D90)...")
    time_agg_dict = {
        "AMT_BALANCE": ["mean", "max", "min"],
        "CC_LIMIT_USE": ["mean", "max", "min", "std"],
        "AMT_DRAWINGS_ATM_CURRENT": ["mean", "sum"],
        "AMT_PAYMENT_CURRENT": ["mean", "sum"],
        "SK_DPD": ["mean", "max", "sum"],
        "CC_LATE_PAYMENT": ["mean", "sum"],
        "CC_CRITICAL_DPD": ["mean", "sum"],
        "CC_PAYMENT_QUALITY": ["mean", "min"],
        "CC_CASH_ADVANCE_INTENSITY": ["mean", "max"],
    }

    for period in [12, 24, 48]:
        cc_period = cc[cc["MONTHS_BALANCE"] >= -period]
        if len(cc_period) > 0:
            cc_time_agg = cc_period.groupby("SK_ID_CURR").agg(time_agg_dict)
            cc_time_agg.columns = [
                f"CC_D{period * 30}_" + "_".join(col)
                for col in cc_time_agg.columns
            ]

            time_numeric_cols = cc_time_agg.select_dtypes(
                include=[np.number]
            ).columns.tolist()
            time_inf_mask = np.isinf(cc_time_agg[time_numeric_cols])
            time_overflow_mask = cc_time_agg[time_numeric_cols] > 1e15
            cc_time_agg.loc[:, time_numeric_cols] = cc_time_agg[
                time_numeric_cols
            ].mask(time_inf_mask | time_overflow_mask, 0)

            cc_agg = cc_agg.merge(
                cc_time_agg, left_index=True, right_index=True, how="left"
            )

    print("Creating active vs closed contract segmentations...")
    cc_active = (
        cc[cc["NAME_CONTRACT_STATUS_Active"] == 1]
        if "NAME_CONTRACT_STATUS_Active" in cc.columns
        else cc[cc.select_dtypes(include=[np.uint8]).columns.tolist()[0] == 1]
    )
    cc_closed = (
        cc[cc["NAME_CONTRACT_STATUS_Completed"] == 1]
        if "NAME_CONTRACT_STATUS_Completed" in cc.columns
        else cc[cc.select_dtypes(include=[np.uint8]).columns.tolist()[-1] == 1]
    )

    for subset, suffix in [(cc_active, "ACTIVE"), (cc_closed, "CLOSED")]:
        if len(subset) > 0:
            subset_agg = subset.groupby("SK_ID_CURR").agg(
                {
                    "CC_LIMIT_USE": ["mean", "max"],
                    "CC_LATE_PAYMENT": ["mean", "sum"],
                    "CC_PAYMENT_QUALITY": ["mean", "min"],
                    "AMT_BALANCE": ["mean", "max"],
                }
            )
            subset_agg.columns = [
                f"CC_{suffix}_" + "_".join(col) for col in subset_agg.columns
            ]

            subset_numeric_cols = subset_agg.select_dtypes(
                include=[np.number]
            ).columns.tolist()
            subset_inf_mask = np.isinf(subset_agg[subset_numeric_cols])
            subset_overflow_mask = subset_agg[subset_numeric_cols] > 1e15
            subset_agg.loc[:, subset_numeric_cols] = subset_agg[
                subset_numeric_cols
            ].mask(subset_inf_mask | subset_overflow_mask, 0)

            cc_agg = cc_agg.merge(
                subset_agg, left_index=True, right_index=True, how="left"
            )

    cc_agg = cc_agg.reset_index()

    final_numeric_cols = cc_agg.select_dtypes(
        include=[np.number]
    ).columns.tolist()
    final_nan_count = cc_agg[final_numeric_cols].isna().sum().sum()
    final_inf_count = np.isinf(cc_agg[final_numeric_cols]).sum().sum()
    final_overflow_count = (cc_agg[final_numeric_cols] > 1e15).sum().sum()

    print(f"Data Quality Check - Initial Rows: {initial_rows:,}")
    print(f"Final Features: {len(cc_agg.columns) - 1}, Missing Flags: 5")
    print(
        f"NaN: {final_nan_count}, INF: {final_inf_count}, Overflow: {final_overflow_count}"
    )

    outlier_cols = (
        cc_agg[final_numeric_cols].select_dtypes(include=[np.number]).columns
    )
    for col in outlier_cols[:3]:
        q1, q3 = cc_agg[col].quantile([0.25, 0.75])
        iqr_outliers = (
            (cc_agg[col] < (q1 - 1.5 * (q3 - q1)))
            | (cc_agg[col] > (q3 + 1.5 * (q3 - q1)))
        ).sum()
        print(
            f"{col}: min={cc_agg[col].min():.2f}, max={cc_agg[col].max():.2f}, outliers_iqr={iqr_outliers}"
        )

    print("Merging credit card features to main datasets...")
    for dataset_name in ["application_train", "application_test"]:
        initial_shape = data[dataset_name].shape
        data[dataset_name] = data[dataset_name].merge(
            cc_agg, on="SK_ID_CURR", how="left"
        )
        new_features = data[dataset_name].shape[1] - initial_shape[1]
        print(
            f"{dataset_name}: Shape {initial_shape} -> {data[dataset_name].shape}, +{new_features} features"
        )
        if data[dataset_name].shape[0] != initial_shape[0]:
            print(
                f"WARNING: Row count changed from {initial_shape[0]} to {data[dataset_name].shape[0]}"
            )

    print("Credit Card Balance Features: COMPLETED")


def engineer_cross_domain_interactions(data):
    """Engineer advanced cross-domain risk interactions combining insights from all credit data sources."""

    print("Engineering Cross-Domain Risk Interactions...")
    print("=" * 45)

    for dataset_name in ["application_train", "application_test"]:
        df = data[dataset_name].copy()
        initial_cols = len(df.columns)

        print(
            f"Creating portfolio-level risk concentrations for {dataset_name}..."
        )

        df["RISK_TOTAL_CREDIT_EXPOSURE"] = (
            df.get("BUREAU_AMT_CREDIT_SUM_SUM", 0)
            + df.get("PREV_AMT_CREDIT_SUM", 0)
            + df.get("CC_AMT_CREDIT_LIMIT_ACTUAL_MAX", 0)
        )

        mask_credit_income = (df["AMT_INCOME_TOTAL"] > 0) & (
            ~df["AMT_INCOME_TOTAL"].isna()
        )
        df["RISK_CREDIT_TO_INCOME_RATIO_MISSING"] = (
            ~mask_credit_income
        ).astype(np.uint8)
        default_credit_income = (
            df.loc[mask_credit_income, "RISK_TOTAL_CREDIT_EXPOSURE"].median()
            / df.loc[mask_credit_income, "AMT_INCOME_TOTAL"].median()
            if mask_credit_income.any()
            else 0
        )
        df["RISK_CREDIT_TO_INCOME_RATIO"] = np.where(
            mask_credit_income,
            df["RISK_TOTAL_CREDIT_EXPOSURE"] / df["AMT_INCOME_TOTAL"],
            default_credit_income,
        )

        df["RISK_PAYMENT_STRESS_SCORE"] = (
            df.get("BUREAU_SK_DPD_MEAN", 0) * 0.3
            + df.get("PREV_SK_DPD_MEAN", 0) * 0.25
            + df.get("CC_SK_DPD_MEAN", 0) * 0.25
            + df.get("INS_DPD_MEAN", 0) * 0.2
        )

        df["RISK_CHRONIC_DELINQUENCY"] = (
            df.get("BUREAU_DPD_CHRONIC_SUM", 0)
            + df.get("CC_CC_CHRONIC_DPD_SUM", 0)
            + df.get("INS_IS_LATE_60_SUM", 0)
        )

        print(f"Creating behavioral consistency metrics for {dataset_name}...")

        payment_behaviors = [
            "BUREAU_PAYMENT_QUALITY_MEAN",
            "CC_CC_PAYMENT_QUALITY_MEAN",
            "INS_PAYMENT_QUALITY_MEAN",
        ]
        available_behaviors = [
            col for col in payment_behaviors if col in df.columns
        ]
        if available_behaviors:
            df["RISK_PAYMENT_CONSISTENCY"] = (
                df[available_behaviors].std(axis=1, skipna=True).fillna(0)
            )
        else:
            df["RISK_PAYMENT_CONSISTENCY"] = 0

        df["RISK_UTILIZATION_EFFICIENCY"] = df.get(
            "CC_CC_LIMIT_USE_MEAN", 0
        ) * df.get("BUREAU_CREDIT_ACTIVE_BINARY", 1)

        recent_cols = [
            col for col in df.columns if "D365" in col or "RECENT" in col
        ]
        if recent_cols:
            df["RISK_RECENT_BEHAVIOR_SHIFT"] = (
                df[recent_cols[:5]].mean(axis=1, skipna=True).fillna(0)
            )
        else:
            df["RISK_RECENT_BEHAVIOR_SHIFT"] = 0

        print(f"Creating financial stress indicators for {dataset_name}...")

        cc_critical = df.get("CC_CC_CRITICAL_DPD_SUM", 0)
        instal_high = df.get("INS_HIGH_RISK_DPD_COUNT", 0)
        bureau_overdue = df.get("BUREAU_CREDIT_OVERDUE_SUM", 0)

        df["RISK_FINANCIAL_STRESS"] = (
            np.where(cc_critical > 0, 1, 0) * 3
            + np.where(instal_high > 0, 1, 0) * 2
            + np.where(bureau_overdue > 0, 1, 0) * 1
        )

        mask_cash_dependency = (
            df.get("CC_AMT_PAYMENT_CURRENT_SUM", 0) > 0
        ) & (
            ~df.get(
                "CC_AMT_PAYMENT_CURRENT_SUM", pd.Series([np.nan] * len(df))
            ).isna()
        )
        df["RISK_CASH_DEPENDENCY_MISSING"] = (~mask_cash_dependency).astype(
            np.uint8
        )
        default_cash_dependency = (
            df.loc[
                mask_cash_dependency, "CC_CC_CASH_ADVANCE_INTENSITY_SUM"
            ].median()
            / df.loc[
                mask_cash_dependency, "CC_AMT_PAYMENT_CURRENT_SUM"
            ].median()
            if mask_cash_dependency.any()
            else 0
        )
        df["RISK_CASH_DEPENDENCY"] = np.where(
            mask_cash_dependency,
            df.get("CC_CC_CASH_ADVANCE_INTENSITY_SUM", 0)
            / df.get("CC_AMT_PAYMENT_CURRENT_SUM", 1),
            default_cash_dependency,
        )

        bureau_bad = df.get("BUREAU_CREDIT_ACTIVE_BAD_RATE", 0)
        cc_late = df.get("CC_CC_LATE_PAYMENT_MEAN", 0)
        instal_late = df.get("INS_LATE_PAYMENT_MEAN", 0)

        df["RISK_MULTI_PRODUCT_DEFAULT"] = (
            np.where(bureau_bad > 0.1, 1, 0)
            + np.where(cc_late > 0.1, 1, 0)
            + np.where(instal_late > 0.1, 1, 0)
        )

        print(f"Creating temporal risk evolution for {dataset_name}...")

        payment_trend_cols = [
            col
            for col in df.columns
            if any(x in col for x in ["D90", "D180", "D365"])
            and "PAYMENT" in col
        ]
        if len(payment_trend_cols) >= 2:
            df["RISK_PAYMENT_DETERIORATION"] = (
                df[payment_trend_cols[-1]] - df[payment_trend_cols[0]]
            )
        else:
            df["RISK_PAYMENT_DETERIORATION"] = 0

        mask_growth_instability = (df["AMT_INCOME_TOTAL"] > 0) & (
            ~df["AMT_INCOME_TOTAL"].isna()
        )
        df["RISK_CREDIT_GROWTH_INSTABILITY_MISSING"] = (
            ~mask_growth_instability
        ).astype(np.uint8)
        credit_to_income = np.where(
            mask_growth_instability,
            df["RISK_TOTAL_CREDIT_EXPOSURE"] / df["AMT_INCOME_TOTAL"],
            0,
        )
        days_credit_years = df.get("BUREAU_DAYS_CREDIT_MEAN", 0) / 365
        df["RISK_CREDIT_GROWTH_INSTABILITY"] = (
            credit_to_income - days_credit_years
        )

        bureau_count = df.get("BUREAU_SK_ID_BUREAU_COUNT", 0)
        prev_count = df.get("PREV_SK_ID_PREV_COUNT", 0)
        cc_count = df.get("CC_COUNT", 0)

        portfolio_df = pd.DataFrame(
            {"bureau": bureau_count, "prev": prev_count, "cc": cc_count}
        )
        df["RISK_PORTFOLIO_CONCENTRATION"] = portfolio_df.std(axis=1).fillna(0)

        print(
            f"Creating emergency financial behavior indicators for {dataset_name}..."
        )

        df["RISK_EMERGENCY_PATTERN"] = (
            df.get("CC_CC_ATM_LIMIT_RATIO_MAX", 0) * 0.4
            + df.get("PREV_REFUSED_RATE", 0) * 0.3
            + df.get("INS_PAYMENT_STRESS_MEAN", 0) * 0.3
        )

        mask_dependency = (
            (df["AMT_INCOME_TOTAL"] > 0)
            & (df.get("DAYS_EMPLOYED", 0) < 0)
            & (~df["AMT_INCOME_TOTAL"].isna())
            & (~df.get("DAYS_EMPLOYED", pd.Series([np.nan] * len(df))).isna())
        )
        df["RISK_CREDIT_DEPENDENCY_MISSING"] = (~mask_dependency).astype(
            np.uint8
        )
        income_years = np.where(
            mask_dependency,
            df["AMT_INCOME_TOTAL"] * df.get("DAYS_EMPLOYED", -1) / -365,
            1,
        )

        if mask_dependency.any() and len(income_years[mask_dependency]) > 0:
            median_income_years = np.median(income_years[mask_dependency])
            if median_income_years != 0:
                default_dependency = (
                    df.loc[
                        mask_dependency, "RISK_TOTAL_CREDIT_EXPOSURE"
                    ].median()
                    / median_income_years
                )
            else:
                default_dependency = 0
        else:
            default_dependency = 0

        df["RISK_CREDIT_DEPENDENCY"] = np.where(
            mask_dependency & (income_years != 0),
            df["RISK_TOTAL_CREDIT_EXPOSURE"] / income_years,
            default_dependency,
        )

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        inf_mask = np.isinf(df[numeric_cols])
        overflow_mask = df[numeric_cols] > 1e15
        df.loc[:, numeric_cols] = df[numeric_cols].mask(
            inf_mask | overflow_mask, 0
        )

        new_features = len(df.columns) - initial_cols
        risk_features = [col for col in df.columns if col.startswith("RISK_")]

        final_nan_count = df[numeric_cols].isna().sum().sum()
        final_inf_count = np.isinf(df[numeric_cols]).sum().sum()
        final_overflow_count = (df[numeric_cols] > 1e15).sum().sum()

        print(f"Data Quality Check - {dataset_name}")
        print(f"New Features: {new_features}, Missing Flags: 5")
        print(
            f"NaN: {final_nan_count}, INF: {final_inf_count}, Overflow: {final_overflow_count}"
        )

        outlier_cols = [col for col in risk_features if col in numeric_cols][
            :3
        ]
        for col in outlier_cols:
            if len(df[col].dropna()) > 0:
                q1, q3 = df[col].quantile([0.25, 0.75])
                iqr_outliers = (
                    (df[col] < (q1 - 1.5 * (q3 - q1)))
                    | (df[col] > (q3 + 1.5 * (q3 - q1)))
                ).sum()
                print(
                    f"{col}: min={df[col].min():.2f}, max={df[col].max():.2f}, outliers_iqr={iqr_outliers}"
                )

        print(f"Shape: {data[dataset_name].shape} -> {df.shape}")
        if df.shape[0] != data[dataset_name].shape[0]:
            print(
                f"WARNING: Row count changed from {data[dataset_name].shape[0]} to {df.shape[0]}"
            )

        data[dataset_name] = df

    print("Cross-Domain Risk Interactions: COMPLETED")


def scale_features_with_nan_handling(
    X_train,
    X_test,
    numeric_cols,
    train_categorical_encoded_df,
    test_categorical_encoded_df,
):
    """Memory-efficient feature scaling with comprehensive integrity monitoring and NaN handling.
    Args:
        X_train (pd.DataFrame): Training dataset with numeric features
        X_test (pd.DataFrame): Test dataset with numeric features
        numeric_cols (list): List of numeric column names
        train_categorical_encoded_df (pd.DataFrame): Encoded categorical features for training
        test_categorical_encoded_df (pd.DataFrame): Encoded categorical features for test
    Returns:
        dict: Dictionary containing scaled features and metadata
    """
    print("Feature Scaling with Full Integrity Monitoring...")
    print("=" * 65)

    print("INITIAL STATE:")
    print(f"  Original numeric features: {len(numeric_cols)}")
    print(
        f"  Train categorical features: {train_categorical_encoded_df.shape[1]}"
    )
    print(
        f"  Test categorical features: {test_categorical_encoded_df.shape[1]}"
    )

    print("\nEXTRACTING NUMERIC DATA:")
    train_numeric_df = X_train[numeric_cols].copy()
    test_numeric_df = X_test[numeric_cols].copy()

    train_inf_counts = np.isinf(train_numeric_df).sum().sum()
    train_nan_counts = train_numeric_df.isnull().sum().sum()
    test_inf_counts = np.isinf(test_numeric_df).sum().sum()
    test_nan_counts = test_numeric_df.isnull().sum().sum()

    print(
        f"  Pre-processing - Train: {train_inf_counts:,} inf | {train_nan_counts:,} NaN"
    )
    print(
        f"  Pre-processing - Test: {test_inf_counts:,} inf | {test_nan_counts:,} NaN"
    )

    print("\nIDENTIFYING PROBLEMATIC COLUMNS:")
    train_nan_ratios = train_numeric_df.isnull().sum() / len(train_numeric_df)
    all_nan_cols = train_nan_ratios[train_nan_ratios >= 0.99].index.tolist()
    high_nan_cols = train_nan_ratios[
        (train_nan_ratios >= 0.8) & (train_nan_ratios < 0.99)
    ].index.tolist()
    medium_nan_cols = train_nan_ratios[
        (train_nan_ratios >= 0.5) & (train_nan_ratios < 0.8)
    ].index.tolist()

    print(f"  All-NaN columns (≥99%): {len(all_nan_cols)}")
    print(f"  High-NaN columns (80-99%): {len(high_nan_cols)}")
    print(f"  Medium-NaN columns (50-80%): {len(medium_nan_cols)}")

    if len(all_nan_cols) > 0:
        print(
            f"  WARNING: {len(all_nan_cols)} columns will be removed due to excessive NaN"
        )

    valid_numeric_cols = [
        col for col in numeric_cols if col not in all_nan_cols
    ]
    print(f"  Valid numeric features retained: {len(valid_numeric_cols)}")

    print("\nCLEANING NUMERIC DATA:")
    train_numeric_clean = train_numeric_df[valid_numeric_cols].copy()
    test_numeric_clean = test_numeric_df[valid_numeric_cols].copy()
    del train_numeric_df, test_numeric_df

    pre_clean_train_nan = train_numeric_clean.isnull().sum().sum()
    pre_clean_test_nan = test_numeric_clean.isnull().sum().sum()

    train_numeric_clean = train_numeric_clean.replace(
        [np.inf, -np.inf], np.nan
    )
    test_numeric_clean = test_numeric_clean.replace([np.inf, -np.inf], np.nan)

    post_inf_train_nan = train_numeric_clean.isnull().sum().sum()
    post_inf_test_nan = test_numeric_clean.isnull().sum().sum()

    print(
        f"  Inf→NaN conversion - Train: {post_inf_train_nan - pre_clean_train_nan:,} new NaN"
    )
    print(
        f"  Inf→NaN conversion - Test: {post_inf_test_nan - pre_clean_test_nan:,} new NaN"
    )

    extreme_outliers_clipped = 0
    for col in valid_numeric_cols:
        train_col_data = train_numeric_clean[col]
        if train_col_data.notna().sum() > 0:
            q99 = train_col_data.quantile(0.99)
            q01 = train_col_data.quantile(0.01)

            pre_clip_train = (train_col_data > q99).sum() + (
                train_col_data < q01
            ).sum()
            pre_clip_test = (test_numeric_clean[col] > q99).sum() + (
                test_numeric_clean[col] < q01
            ).sum()

            train_numeric_clean[col] = train_col_data.clip(
                lower=q01, upper=q99
            )
            test_numeric_clean[col] = test_numeric_clean[col].clip(
                lower=q01, upper=q99
            )

            extreme_outliers_clipped += pre_clip_train + pre_clip_test

    print(
        f"  Extreme outliers clipped (1%/99% quantiles): {extreme_outliers_clipped:,}"
    )

    print("\nIMPUTING REMAINING NaN VALUES:")
    imputed_values = 0
    for col in valid_numeric_cols:
        train_col_nan = train_numeric_clean[col].isnull().sum()
        test_col_nan = test_numeric_clean[col].isnull().sum()

        if train_numeric_clean[col].notna().sum() > 0:
            median_val = train_numeric_clean[col].median()
            train_numeric_clean[col] = train_numeric_clean[col].fillna(
                median_val
            )
            test_numeric_clean[col] = test_numeric_clean[col].fillna(
                median_val
            )
        else:
            train_numeric_clean[col] = train_numeric_clean[col].fillna(0)
            test_numeric_clean[col] = test_numeric_clean[col].fillna(0)

        imputed_values += train_col_nan + test_col_nan

    print(f"  Total values imputed: {imputed_values:,}")

    train_categorical_filled_df = train_categorical_encoded_df.fillna(0)
    test_categorical_filled_df = test_categorical_encoded_df.fillna(0)

    cat_train_filled = (
        train_categorical_encoded_df.isnull().sum().sum()
        - train_categorical_filled_df.isnull().sum().sum()
    )
    cat_test_filled = (
        test_categorical_encoded_df.isnull().sum().sum()
        - test_categorical_filled_df.isnull().sum().sum()
    )
    print(
        f"  Categorical NaN filled - Train: {cat_train_filled:,} | Test: {cat_test_filled:,}"
    )

    print("\nAPPLYING ROBUST SCALING:")
    final_train_nan = train_numeric_clean.isnull().sum().sum()
    final_test_nan = test_numeric_clean.isnull().sum().sum()
    print(
        f"  Pre-scaling NaN check - Train: {final_train_nan} | Test: {final_test_nan}"
    )

    scaler_robust = RobustScaler()
    train_numeric_scaled = scaler_robust.fit_transform(train_numeric_clean)
    test_numeric_scaled = scaler_robust.transform(test_numeric_clean)

    train_numeric_scaled_df = pd.DataFrame(
        train_numeric_scaled,
        columns=valid_numeric_cols,
        index=train_numeric_clean.index,
    )
    test_numeric_scaled_df = pd.DataFrame(
        test_numeric_scaled,
        columns=valid_numeric_cols,
        index=test_numeric_clean.index,
    )

    scaled_train_nan = np.isnan(train_numeric_scaled).sum()
    scaled_test_nan = np.isnan(test_numeric_scaled).sum()
    scaled_train_inf = np.isinf(train_numeric_scaled).sum()
    scaled_test_inf = np.isinf(test_numeric_scaled).sum()

    print(
        f"  Post-scaling integrity - Train: {scaled_train_nan} NaN | {scaled_train_inf} inf"
    )
    print(
        f"  Post-scaling integrity - Test: {scaled_test_nan} NaN | {scaled_test_inf} inf"
    )

    print("\nCOMBINING FEATURE MATRICES:")
    train_final_features_df = pd.concat(
        [train_numeric_scaled_df, train_categorical_filled_df], axis=1
    )
    test_final_features_df = pd.concat(
        [test_numeric_scaled_df, test_categorical_filled_df], axis=1
    )

    print(
        f"  Combined shapes - Train: {train_final_features_df.shape} | Test: {test_final_features_df.shape}"
    )

    final_combined_train_nan = train_final_features_df.isnull().sum().sum()
    final_combined_test_nan = test_final_features_df.isnull().sum().sum()
    final_combined_train_inf = (
        np.isinf(train_final_features_df.select_dtypes(include=[np.number]))
        .sum()
        .sum()
    )
    final_combined_test_inf = (
        np.isinf(test_final_features_df.select_dtypes(include=[np.number]))
        .sum()
        .sum()
    )

    print(
        f"  Final integrity - Train: {final_combined_train_nan:,} NaN | {final_combined_train_inf:,} inf"
    )
    print(
        f"  Final integrity - Test: {final_combined_test_nan:,} NaN | {final_combined_test_inf:,} inf"
    )

    train_memory_mb = (
        train_final_features_df.memory_usage(deep=True).sum() / 1024**2
    )
    test_memory_mb = (
        test_final_features_df.memory_usage(deep=True).sum() / 1024**2
    )
    total_memory = train_memory_mb + test_memory_mb

    print("\nFINAL RESULTS:")
    print(f"  Features removed (all-NaN): {len(all_nan_cols)}")
    print(f"  Features retained: {train_final_features_df.shape[1]}")
    print(
        f"  Memory - Train: {train_memory_mb:.1f}MB | Test: {test_memory_mb:.1f}MB | Total: {total_memory:.1f}MB"
    )
    print(f"  Available RAM: ~{6174 - total_memory:.0f}MB")

    del (
        train_numeric_clean,
        test_numeric_clean,
        train_numeric_scaled_df,
        test_numeric_scaled_df,
    )
    del train_categorical_filled_df, test_categorical_filled_df

    print("=" * 65)
    print("Feature Scaling: COMPLETED WITH FULL INTEGRITY VALIDATION")

    return {
        "X_train_scaled": train_final_features_df,
        "X_test_scaled": test_final_features_df,
        "scaler": scaler_robust,
        "feature_names": train_final_features_df.columns.tolist(),
        "n_features": train_final_features_df.shape[1],
        "removed_cols": all_nan_cols,
        "valid_numeric_cols": valid_numeric_cols,
    }


def generate_pca_components_chunked(X_train_scaled, X_test_scaled):
    """Memory-efficient PCA generation using chunked processing and IncrementalPCA for train and test.
    Args:
        X_train_scaled (pd.DataFrame): Scaled training dataset
        X_test_scaled (pd.DataFrame): Scaled test dataset
    Returns:
        dict: Dictionary containing PCA features and model metadata
    """
    print("PCA Components Generation with Full Integrity Monitoring...")
    print("=" * 65)

    print("INITIAL INPUT VALIDATION:")
    print(f"  Train scaled shape: {X_train_scaled.shape}")
    print(f"  Test scaled shape: {X_test_scaled.shape}")
    print(
        f"  Train data type: {X_train_scaled.dtypes.value_counts().to_dict()}"
    )

    train_initial_nan = X_train_scaled.isnull().sum().sum()
    test_initial_nan = X_test_scaled.isnull().sum().sum()
    train_initial_inf = (
        np.isinf(X_train_scaled.select_dtypes(include=[np.number])).sum().sum()
    )
    test_initial_inf = (
        np.isinf(X_test_scaled.select_dtypes(include=[np.number])).sum().sum()
    )

    print(
        f"  Initial integrity - Train: {train_initial_nan:,} NaN | {train_initial_inf:,} inf"
    )
    print(
        f"  Initial integrity - Test: {test_initial_nan:,} NaN | {test_initial_inf:,} inf"
    )

    train_memory_initial = (
        X_train_scaled.memory_usage(deep=True).sum() / 1024**2
    )
    test_memory_initial = X_test_scaled.memory_usage(deep=True).sum() / 1024**2
    print(
        f"  Initial memory - Train: {train_memory_initial:.1f}MB | Test: {test_memory_initial:.1f}MB"
    )

    print("\nDATA PREPARATION:")
    X_train_scaled_clean = X_train_scaled.copy()
    X_test_scaled_clean = X_test_scaled.copy()

    if train_initial_nan > 0 or test_initial_nan > 0:
        print(
            f"  WARNING: Filling {train_initial_nan + test_initial_nan:,} NaN values with 0"
        )
        X_train_scaled_clean = X_train_scaled_clean.fillna(0)
        X_test_scaled_clean = X_test_scaled_clean.fillna(0)

    if train_initial_inf > 0 or test_initial_inf > 0:
        print(
            f"  WARNING: Replacing {train_initial_inf + test_initial_inf:,} infinite values with 0"
        )
        X_train_scaled_clean = X_train_scaled_clean.replace(
            [np.inf, -np.inf], 0
        )
        X_test_scaled_clean = X_test_scaled_clean.replace([np.inf, -np.inf], 0)

    print("  Data validation: PASSED")

    print("\nSTATISTICAL BASELINE:")
    train_stats_pre = X_train_scaled_clean.describe()
    print(
        f"  Train features mean range: [{train_stats_pre.loc['mean'].min():.4f}, {train_stats_pre.loc['mean'].max():.4f}]"
    )
    print(
        f"  Train features std range: [{train_stats_pre.loc['std'].min():.4f}, {train_stats_pre.loc['std'].max():.4f}]"
    )
    print(
        f"  Zero variance features: {(train_stats_pre.loc['std'] == 0).sum()}"
    )

    print("\nPCA CONFIGURATION:")
    n_components = min(50, X_train_scaled_clean.shape[1] // 2)
    chunk_size = 50000
    print(f"  Target components: {n_components}")
    print(f"  Chunk size: {chunk_size:,} samples")
    print(f"  Input features: {X_train_scaled_clean.shape[1]}")

    ipca = IncrementalPCA(n_components=n_components, batch_size=chunk_size)

    print("\nFITTING PCA MODEL:")
    n_train_chunks = (len(X_train_scaled_clean) + chunk_size - 1) // chunk_size

    for i in range(n_train_chunks):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, len(X_train_scaled_clean))

        chunk = X_train_scaled_clean.iloc[start_idx:end_idx].values
        chunk_nan_check = np.isnan(chunk).sum()
        chunk_inf_check = np.isinf(chunk).sum()

        if chunk_nan_check > 0 or chunk_inf_check > 0:
            print(
                f"    ALERT: Chunk {i + 1} has {chunk_nan_check} NaN, {chunk_inf_check} inf"
            )

        ipca.partial_fit(chunk)
        print(
            f"    Chunk {i + 1}/{n_train_chunks}: Fitted {end_idx - start_idx:,} samples"
        )
        del chunk

    print("\nTRANSFORMING TRAIN DATA:")
    train_pca_chunks = []

    for i in range(n_train_chunks):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, len(X_train_scaled_clean))

        chunk = X_train_scaled_clean.iloc[start_idx:end_idx].values
        pca_chunk = ipca.transform(chunk)

        chunk_output_nan = np.isnan(pca_chunk).sum()
        chunk_output_inf = np.isinf(pca_chunk).sum()
        if chunk_output_nan > 0 or chunk_output_inf > 0:
            print(
                f"    ALERT: Output chunk {i + 1} has {chunk_output_nan} NaN, {chunk_output_inf} inf"
            )

        train_pca_chunks.append(pca_chunk)
        print(f"    Transformed train chunk {i + 1}/{n_train_chunks}")
        del chunk

    train_pca_features_combined = np.vstack(train_pca_chunks)
    del train_pca_chunks

    print("\nTRANSFORMING TEST DATA:")
    n_test_chunks = (len(X_test_scaled_clean) + chunk_size - 1) // chunk_size
    test_pca_chunks = []

    for i in range(n_test_chunks):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, len(X_test_scaled_clean))

        chunk = X_test_scaled_clean.iloc[start_idx:end_idx].values
        pca_chunk = ipca.transform(chunk)

        chunk_output_nan = np.isnan(pca_chunk).sum()
        chunk_output_inf = np.isinf(pca_chunk).sum()
        if chunk_output_nan > 0 or chunk_output_inf > 0:
            print(
                f"    ALERT: Output chunk {i + 1} has {chunk_output_nan} NaN, {chunk_output_inf} inf"
            )

        test_pca_chunks.append(pca_chunk)
        print(f"    Transformed test chunk {i + 1}/{n_test_chunks}")
        del chunk

    test_pca_features_combined = np.vstack(test_pca_chunks)
    del test_pca_chunks

    print("\nCREATING OUTPUT DATAFRAMES:")
    pca_cols = [f"PCA_{i + 1}" for i in range(n_components)]
    train_pca_df = pd.DataFrame(
        train_pca_features_combined,
        columns=pca_cols,
        index=X_train_scaled_clean.index,
        dtype="float32",
    )
    test_pca_df = pd.DataFrame(
        test_pca_features_combined,
        columns=pca_cols,
        index=X_test_scaled_clean.index,
        dtype="float32",
    )

    print(f"  Train PCA shape: {train_pca_df.shape}")
    print(f"  Test PCA shape: {test_pca_df.shape}")

    final_train_nan = train_pca_df.isnull().sum().sum()
    final_test_nan = test_pca_df.isnull().sum().sum()
    final_train_inf = np.isinf(train_pca_df).sum().sum()
    final_test_inf = np.isinf(test_pca_df).sum().sum()

    print(
        f"  Final integrity - Train: {final_train_nan} NaN | {final_train_inf} inf"
    )
    print(
        f"  Final integrity - Test: {final_test_nan} NaN | {final_test_inf} inf"
    )

    print("\nPCA ANALYSIS:")
    explained_var = ipca.explained_variance_ratio_.sum()
    cumulative_var = np.cumsum(ipca.explained_variance_ratio_)

    var_95_idx = np.where(cumulative_var >= 0.95)[0]
    var_99_idx = np.where(cumulative_var >= 0.99)[0]

    print(f"  Total explained variance: {explained_var:.4f}")
    print(
        f"  First component variance: {ipca.explained_variance_ratio_[0]:.4f}"
    )
    print(
        f"  Last component variance: {ipca.explained_variance_ratio_[-1]:.6f}"
    )
    if len(var_95_idx) > 0:
        print(f"  95% variance reached at component: {var_95_idx[0] + 1}")
    if len(var_99_idx) > 0:
        print(f"  99% variance reached at component: {var_99_idx[0] + 1}")

    print("\nSTATISTICAL COMPARISON:")
    train_stats_post = train_pca_df.describe()
    print(
        f"  PCA features mean range: [{train_stats_post.loc['mean'].min():.4f}, {train_stats_post.loc['mean'].max():.4f}]"
    )
    print(
        f"  PCA features std range: [{train_stats_post.loc['std'].min():.4f}, {train_stats_post.loc['std'].max():.4f}]"
    )

    train_memory_mb = train_pca_df.memory_usage(deep=True).sum() / 1024**2
    test_memory_mb = test_pca_df.memory_usage(deep=True).sum() / 1024**2
    total_memory = train_memory_mb + test_memory_mb
    memory_reduction = (
        train_memory_initial + test_memory_initial
    ) - total_memory

    print("\nMEMORY ANALYSIS:")
    print(f"  Train PCA memory: {train_memory_mb:.1f}MB")
    print(f"  Test PCA memory: {test_memory_mb:.1f}MB")
    print(f"  Total PCA memory: {total_memory:.1f}MB")
    print(f"  Memory reduction: {memory_reduction:.1f}MB")
    print(f"  Available RAM: ~{6174 - total_memory:.0f}MB")

    del (
        X_train_scaled_clean,
        X_test_scaled_clean,
        train_pca_features_combined,
        test_pca_features_combined,
    )

    print("=" * 65)
    print("PCA Generation: COMPLETED WITH FULL INTEGRITY VALIDATION")

    return {
        "train_pca_features": train_pca_df,
        "test_pca_features": test_pca_df,
        "pca_model": ipca,
        "explained_variance": explained_var,
        "explained_variance_ratio": ipca.explained_variance_ratio_,
        "n_components": n_components,
        "cumulative_variance": cumulative_var,
    }


def generate_clustering_features_optimized(X_train_pca, X_test_pca):
    """Memory-optimized clustering with vectorized operations and full integrity monitoring.
    Args:
        X_train_pca (pd.DataFrame): Training PCA features
        X_test_pca (pd.DataFrame): Test PCA features
    Returns:
        dict: Dictionary containing clustering features and models
    """

    print("Clustering Features Generation with Full Integrity Monitoring...")
    print("=" * 65)

    print("INITIAL INPUT VALIDATION:")
    print(f"  Train PCA shape: {X_train_pca.shape}")
    print(f"  Test PCA shape: {X_test_pca.shape}")
    print(
        f"  Train PCA data type: {X_train_pca.dtypes.value_counts().to_dict()}"
    )

    train_initial_nan = X_train_pca.isnull().sum().sum()
    test_initial_nan = X_test_pca.isnull().sum().sum()
    train_initial_inf = np.isinf(X_train_pca).sum().sum()
    test_initial_inf = np.isinf(X_test_pca).sum().sum()

    print(
        f"  Initial integrity - Train: {train_initial_nan} NaN | {train_initial_inf} inf"
    )
    print(
        f"  Initial integrity - Test: {test_initial_nan} NaN | {test_initial_inf} inf"
    )

    train_memory_initial = X_train_pca.memory_usage(deep=True).sum() / 1024**2
    test_memory_initial = X_test_pca.memory_usage(deep=True).sum() / 1024**2
    print(
        f"  Initial memory - Train: {train_memory_initial:.1f}MB | Test: {test_memory_initial:.1f}MB"
    )

    print("\nSTATISTICAL BASELINE:")
    train_stats_pre = X_train_pca.describe()
    print(
        f"  PCA features mean range: [{train_stats_pre.loc['mean'].min():.4f}, {train_stats_pre.loc['mean'].max():.4f}]"
    )
    print(
        f"  PCA features std range: [{train_stats_pre.loc['std'].min():.4f}, {train_stats_pre.loc['std'].max():.4f}]"
    )
    print(
        f"  Zero variance PCA features: {(train_stats_pre.loc['std'] == 0).sum()}"
    )

    print("\nSAMPLING CONFIGURATION:")
    n_train_samples = X_train_pca.shape[0]
    n_test_samples = X_test_pca.shape[0]
    sample_size = min(30000, n_train_samples // 10)
    sample_indices = np.random.choice(
        n_train_samples, sample_size, replace=False
    )
    X_sample = X_train_pca.iloc[sample_indices].values

    sample_nan_check = np.isnan(X_sample).sum()
    sample_inf_check = np.isinf(X_sample).sum()
    print(f"  Training sample size: {sample_size:,}")
    print(
        f"  Sample integrity: {sample_nan_check} NaN | {sample_inf_check} inf"
    )

    if sample_nan_check > 0 or sample_inf_check > 0:
        print("  WARNING: Cleaning sample data")
        X_sample = np.nan_to_num(X_sample, nan=0.0, posinf=0.0, neginf=0.0)

    print("\nINITIALIZING OUTPUT ARRAYS:")
    train_clustering_features = np.zeros(
        (n_train_samples, 12), dtype=np.float32
    )
    test_clustering_features = np.zeros((n_test_samples, 12), dtype=np.float32)
    print(
        f"  Train clustering array: {train_clustering_features.shape} ({train_clustering_features.nbytes / 1024**2:.1f}MB)"
    )
    print(
        f"  Test clustering array: {test_clustering_features.shape} ({test_clustering_features.nbytes / 1024**2:.1f}MB)"
    )

    print("\nFITTING CLUSTERING MODELS:")
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=3, max_iter=50)
    mb_kmeans = MiniBatchKMeans(
        n_clusters=8, random_state=42, batch_size=2000, max_iter=50
    )
    birch = Birch(n_clusters=6, threshold=0.3)

    kmeans.fit(X_sample)
    mb_kmeans.fit(X_sample)
    birch.fit(X_sample)

    print(
        f"  KMeans: {kmeans.n_clusters} clusters | Inertia: {kmeans.inertia_:.2f}"
    )
    print(
        f"  MiniBatch KMeans: {mb_kmeans.n_clusters} clusters | Inertia: {mb_kmeans.inertia_:.2f}"
    )
    print(f"  Birch: {birch.n_clusters} clusters")

    def process_clustering_batch(
        data, features_array, start_idx, end_idx, dataset_name
    ):
        batch_data = data[start_idx:end_idx]
        batch_features = np.zeros((end_idx - start_idx, 12), dtype=np.float32)

        batch_nan_check = np.isnan(batch_data).sum()
        batch_inf_check = np.isinf(batch_data).sum()
        if batch_nan_check > 0 or batch_inf_check > 0:
            print(
                f"    ALERT: {dataset_name} batch has {batch_nan_check} NaN, {batch_inf_check} inf"
            )
            batch_data = np.nan_to_num(
                batch_data, nan=0.0, posinf=0.0, neginf=0.0
            )

        kmeans_labels = kmeans.predict(batch_data)
        mb_labels = mb_kmeans.predict(batch_data)
        birch_labels = birch.predict(batch_data)

        batch_features[:, 0] = kmeans_labels
        batch_features[:, 1] = mb_labels
        batch_features[:, 2] = birch_labels

        batch_features[:, 3] = np.min(kmeans.transform(batch_data), axis=1)
        batch_features[:, 4] = np.min(mb_kmeans.transform(batch_data), axis=1)

        batch_features[:, 5] = np.linalg.norm(batch_data, axis=1)
        batch_features[:, 6] = np.mean(
            np.abs(batch_data - np.mean(batch_data, axis=0)), axis=1
        )

        batch_features[:, 7] = (kmeans_labels == mb_labels).astype(np.float32)
        batch_features[:, 8] = (
            batch_features[:, 3] + batch_features[:, 4]
        ) * 0.5

        for i in range(3):
            if i < batch_data.shape[1]:
                quartiles = np.percentile(batch_data[:, i], [25, 50, 75])
                batch_features[:, 9 + i] = np.digitize(
                    batch_data[:, i], quartiles, right=True
                )

        output_nan_check = np.isnan(batch_features).sum()
        output_inf_check = np.isinf(batch_features).sum()
        if output_nan_check > 0 or output_inf_check > 0:
            print(
                f"    ALERT: {dataset_name} output has {output_nan_check} NaN, {output_inf_check} inf"
            )

        features_array[start_idx:end_idx] = batch_features

    print("\nPROCESSING TRAIN DATA:")
    batch_size = 50000
    X_train_values = X_train_pca.values
    n_train_batches = (n_train_samples - 1) // batch_size + 1

    for start_idx in range(0, n_train_samples, batch_size):
        end_idx = min(start_idx + batch_size, n_train_samples)
        process_clustering_batch(
            X_train_values,
            train_clustering_features,
            start_idx,
            end_idx,
            "train",
        )

        batch_num = start_idx // batch_size + 1
        if batch_num % 2 == 0 or batch_num == n_train_batches:
            print(f"    Train batch {batch_num}/{n_train_batches} completed")

    print("\nPROCESSING TEST DATA:")
    X_test_values = X_test_pca.values
    n_test_batches = (n_test_samples - 1) // batch_size + 1

    for start_idx in range(0, n_test_samples, batch_size):
        end_idx = min(start_idx + batch_size, n_test_samples)
        process_clustering_batch(
            X_test_values, test_clustering_features, start_idx, end_idx, "test"
        )

        batch_num = start_idx // batch_size + 1
        if batch_num % 2 == 0 or batch_num == n_test_batches:
            print(f"    Test batch {batch_num}/{n_test_batches} completed")

    print("\nCREATING OUTPUT DATAFRAMES:")
    feature_names = [
        "kmeans_cluster",
        "mb_kmeans_cluster",
        "birch_cluster",
        "kmeans_distance",
        "mb_kmeans_distance",
        "pca_norm",
        "pca_mean_distance",
        "cluster_agreement",
        "avg_distance",
        "pca_1_quartile",
        "pca_2_quartile",
        "pca_3_quartile",
    ]

    train_clustering_df = pd.DataFrame(
        train_clustering_features,
        index=X_train_pca.index,
        columns=feature_names,
        dtype=np.float32,
    )
    test_clustering_df = pd.DataFrame(
        test_clustering_features,
        index=X_test_pca.index,
        columns=feature_names,
        dtype=np.float32,
    )

    print(f"  Train clustering shape: {train_clustering_df.shape}")
    print(f"  Test clustering shape: {test_clustering_df.shape}")

    final_train_nan = train_clustering_df.isnull().sum().sum()
    final_test_nan = test_clustering_df.isnull().sum().sum()
    final_train_inf = np.isinf(train_clustering_df).sum().sum()
    final_test_inf = np.isinf(test_clustering_df).sum().sum()

    print(
        f"  Raw output integrity - Train: {final_train_nan} NaN | {final_train_inf} inf"
    )
    print(
        f"  Raw output integrity - Test: {final_test_nan} NaN | {final_test_inf} inf"
    )

    print("\nOPTIMIZING DATA TYPES:")
    for df in [train_clustering_df, test_clustering_df]:
        df[
            [
                "kmeans_cluster",
                "mb_kmeans_cluster",
                "birch_cluster",
                "cluster_agreement",
            ]
        ] = df[
            [
                "kmeans_cluster",
                "mb_kmeans_cluster",
                "birch_cluster",
                "cluster_agreement",
            ]
        ].astype("int8")

        df[["pca_1_quartile", "pca_2_quartile", "pca_3_quartile"]] = df[
            ["pca_1_quartile", "pca_2_quartile", "pca_3_quartile"]
        ].astype("int8")

    optimized_train_nan = train_clustering_df.isnull().sum().sum()
    optimized_test_nan = test_clustering_df.isnull().sum().sum()
    print(
        f"  Post-optimization integrity - Train: {optimized_train_nan} NaN | Test: {optimized_test_nan} NaN"
    )

    print("\nSTATISTICAL ANALYSIS:")
    train_stats_post = train_clustering_df.describe()
    print(
        f"  Cluster labels range: [{train_stats_post.loc['min', 'kmeans_cluster']:.0f}, {train_stats_post.loc['max', 'birch_cluster']:.0f}]"
    )
    print(
        f"  Distance features range: [{train_stats_post.loc['min', 'kmeans_distance']:.4f}, {train_stats_post.loc['max', 'pca_norm']:.2f}]"
    )
    print(
        f"  Cluster agreement mean: {train_stats_post.loc['mean', 'cluster_agreement']:.3f}"
    )

    train_memory_mb = (
        train_clustering_df.memory_usage(deep=True).sum() / 1024**2
    )
    test_memory_mb = test_clustering_df.memory_usage(deep=True).sum() / 1024**2
    total_memory = train_memory_mb + test_memory_mb
    memory_increase = total_memory - (
        train_memory_initial + test_memory_initial
    )

    print("\nMEMORY ANALYSIS:")
    print(f"  Train clustering memory: {train_memory_mb:.1f}MB")
    print(f"  Test clustering memory: {test_memory_mb:.1f}MB")
    print(f"  Total clustering memory: {total_memory:.1f}MB")
    print(f"  Memory increase: +{memory_increase:.1f}MB")
    print(f"  Available RAM: ~{6174 - total_memory:.0f}MB")

    print("=" * 65)
    print(
        "Clustering Features Generation: COMPLETED WITH FULL INTEGRITY VALIDATION"
    )

    return {
        "train_clustering_features": train_clustering_df,
        "test_clustering_features": test_clustering_df,
        "models": {"kmeans": kmeans, "mb_kmeans": mb_kmeans, "birch": birch},
        "n_features": train_clustering_df.shape[1],
    }


def generate_manifold_features_optimized(X_train_pca, X_test_pca):
    """
    Optimized manifold learning with sklearn TSNE fallback and full integrity monitoring.
    Parameters
    ----------
    X_train_pca : pd.DataFrame
        Training data after PCA transformation, shape (n_samples, n_features)
    X_test_pca : pd.DataFrame
        Test data after PCA transformation, shape (n_samples, n_features)
    Returns
    -------
    dict
        Dictionary containing:
        - 'train_manifold_features': pd.DataFrame with manifold features for training
        - 'test_manifold_features': pd.DataFrame with manifold features for test
        - 'models': dict with fitted models (tsne, isolation_forest, nn_model)
        - 'n_features': int, number of generated features
        - 'processing_time': float, total processing time in seconds
    """

    print("Manifold Features Generation with SKLEARN FALLBACK...")
    print("=" * 65)

    start_time = time.perf_counter()

    print("INITIAL INPUT VALIDATION:")
    print(f"  Train PCA shape: {X_train_pca.shape}")
    print(f"  Test PCA shape: {X_test_pca.shape}")
    print(
        f"  Train PCA data type: {X_train_pca.dtypes.value_counts().to_dict()}"
    )

    train_initial_nan = X_train_pca.isnull().sum().sum()
    test_initial_nan = X_test_pca.isnull().sum().sum()
    train_initial_inf = np.isinf(X_train_pca).sum().sum()
    test_initial_inf = np.isinf(X_test_pca).sum().sum()

    print(
        f"  Initial integrity - Train: {train_initial_nan} NaN | {train_initial_inf} inf"
    )
    print(
        f"  Initial integrity - Test: {test_initial_nan} NaN | {test_initial_inf} inf"
    )

    train_memory_initial = X_train_pca.memory_usage(deep=True).sum() / 1024**2
    test_memory_initial = X_test_pca.memory_usage(deep=True).sum() / 1024**2
    print(
        f"  Initial memory - Train: {train_memory_initial:.1f}MB | Test: {test_memory_initial:.1f}MB"
    )

    print("\nDATA PREPARATION:")
    X_train_pca_array = X_train_pca.values.astype("float32", copy=False)
    X_test_pca_array = X_test_pca.values.astype("float32", copy=False)
    n_train_samples = len(X_train_pca_array)
    n_test_samples = len(X_test_pca_array)
    sample_size = min(n_train_samples, 15000)

    array_train_nan = np.isnan(X_train_pca_array).sum()
    array_test_nan = np.isnan(X_test_pca_array).sum()
    array_train_inf = np.isinf(X_train_pca_array).sum()
    array_test_inf = np.isinf(X_test_pca_array).sum()

    print(
        f"  Array conversion integrity - Train: {array_train_nan} NaN | {array_train_inf} inf"
    )
    print(
        f"  Array conversion integrity - Test: {array_test_nan} NaN | {array_test_inf} inf"
    )
    print(f"  Sample size for model fitting: {sample_size:,}")

    if (
        array_train_nan > 0
        or array_test_nan > 0
        or array_train_inf > 0
        or array_test_inf > 0
    ):
        print("  WARNING: Cleaning arrays before processing")
        X_train_pca_array = np.nan_to_num(
            X_train_pca_array, nan=0.0, posinf=0.0, neginf=0.0
        )
        X_test_pca_array = np.nan_to_num(
            X_test_pca_array, nan=0.0, posinf=0.0, neginf=0.0
        )

    print("\nSAMPLING FOR MODEL FITTING:")
    np.random.seed(42)
    sample_indices = np.random.choice(
        n_train_samples, sample_size, replace=False
    )
    X_sample = X_train_pca_array[sample_indices]

    sample_nan_check = np.isnan(X_sample).sum()
    sample_inf_check = np.isinf(X_sample).sum()
    sample_stats = [
        X_sample.mean(),
        X_sample.std(),
        X_sample.min(),
        X_sample.max(),
    ]

    print(
        f"  Sample integrity: {sample_nan_check} NaN | {sample_inf_check} inf"
    )
    print(
        f"  Sample statistics: mean={sample_stats[0]:.4f}, std={sample_stats[1]:.4f}"
    )
    print(f"  Sample range: [{sample_stats[2]:.4f}, {sample_stats[3]:.4f}]")

    print("\nINITIALIZING OUTPUT ARRAYS:")
    train_manifold_features = np.zeros((n_train_samples, 15), dtype="float32")
    test_manifold_features = np.zeros((n_test_samples, 15), dtype="float32")
    print(
        f"  Train manifold array: {train_manifold_features.shape} ({train_manifold_features.nbytes / 1024**2:.1f}MB)"
    )
    print(
        f"  Test manifold array: {test_manifold_features.shape} ({test_manifold_features.nbytes / 1024**2:.1f}MB)"
    )

    print("\nSKLEARN UMAP FALLBACK (TSNE 3D):")
    t1 = time.perf_counter()
    scaler = StandardScaler()
    X_sample_scaled = scaler.fit_transform(X_sample)

    tsne_reducer = TSNE(
        n_components=3,
        perplexity=min(30, max(5, 8)),
        random_state=42,
        n_jobs=-1,
        verbose=0,
    )
    tsne_sample = tsne_reducer.fit_transform(X_sample_scaled)

    tsne_sample_nan = np.isnan(tsne_sample).sum()
    tsne_sample_inf = np.isinf(tsne_sample).sum()
    print(
        f"  TSNE sample integrity: {tsne_sample_nan} NaN | {tsne_sample_inf} inf"
    )
    print(f"  TSNE sample shape: {tsne_sample.shape}")

    batch_size = 50000
    n_train_batches = (n_train_samples - 1) // batch_size + 1
    n_test_batches = (n_test_samples - 1) // batch_size + 1

    print(
        f"  Processing {n_train_batches} train batches, {n_test_batches} test batches"
    )
    print(
        "  WARNING: TSNE cannot transform new data - using approximate projection"
    )

    knn_projector = NearestNeighbors(
        n_neighbors=5, algorithm="ball_tree", n_jobs=-1
    )
    knn_projector.fit(X_sample_scaled)

    train_tsne_features = []
    for i, start_idx in enumerate(range(0, n_train_samples, batch_size)):
        end_idx = min(start_idx + batch_size, n_train_samples)
        X_batch_scaled = scaler.transform(X_train_pca_array[start_idx:end_idx])

        distances, indices = knn_projector.kneighbors(X_batch_scaled)
        weights = 1.0 / (distances + 1e-8)
        weights = weights / weights.sum(axis=1, keepdims=True)

        batch_tsne = np.zeros((len(X_batch_scaled), 3), dtype="float32")
        for j in range(len(X_batch_scaled)):
            batch_tsne[j] = np.average(
                tsne_sample[indices[j]], weights=weights[j], axis=0
            )

        batch_nan = np.isnan(batch_tsne).sum()
        batch_inf = np.isinf(batch_tsne).sum()
        if batch_nan > 0 or batch_inf > 0:
            print(
                f"    ALERT: Train TSNE batch {i + 1} has {batch_nan} NaN, {batch_inf} inf"
            )

        train_tsne_features.append(batch_tsne)

    test_tsne_features = []
    for i, start_idx in enumerate(range(0, n_test_samples, batch_size)):
        end_idx = min(start_idx + batch_size, n_test_samples)
        X_batch_scaled = scaler.transform(X_test_pca_array[start_idx:end_idx])

        distances, indices = knn_projector.kneighbors(X_batch_scaled)
        weights = 1.0 / (distances + 1e-8)
        weights = weights / weights.sum(axis=1, keepdims=True)

        batch_tsne = np.zeros((len(X_batch_scaled), 3), dtype="float32")
        for j in range(len(X_batch_scaled)):
            batch_tsne[j] = np.average(
                tsne_sample[indices[j]], weights=weights[j], axis=0
            )

        batch_nan = np.isnan(batch_tsne).sum()
        batch_inf = np.isinf(batch_tsne).sum()
        if batch_nan > 0 or batch_inf > 0:
            print(
                f"    ALERT: Test TSNE batch {i + 1} has {batch_nan} NaN, {batch_inf} inf"
            )

        test_tsne_features.append(batch_tsne)

    train_tsne_full = np.vstack(train_tsne_features)
    test_tsne_full = np.vstack(test_tsne_features)

    train_manifold_features[:, 0:3] = train_tsne_full
    train_manifold_features[:, 3] = np.linalg.norm(train_tsne_full, axis=1)

    test_manifold_features[:, 0:3] = test_tsne_full
    test_manifold_features[:, 3] = np.linalg.norm(test_tsne_full, axis=1)

    tsne_time = time.perf_counter() - t1
    print(f"  SKLEARN TSNE completed: {tsne_time:.1f}s")

    print("\nNEAREST NEIGHBORS ANALYSIS:")
    t2 = time.perf_counter()
    nn_model = NearestNeighbors(
        n_neighbors=6, algorithm="ball_tree", n_jobs=-1
    )
    nn_model.fit(X_sample)

    train_distances_batch = []
    for i, start_idx in enumerate(range(0, n_train_samples, batch_size)):
        end_idx = min(start_idx + batch_size, n_train_samples)
        distances, _ = nn_model.kneighbors(
            X_train_pca_array[start_idx:end_idx]
        )

        dist_nan = np.isnan(distances).sum()
        dist_inf = np.isinf(distances).sum()
        if dist_nan > 0 or dist_inf > 0:
            print(
                f"    ALERT: Train NN batch {i + 1} has {dist_nan} NaN, {dist_inf} inf"
            )

        train_distances_batch.append(distances)

    test_distances_batch = []
    for i, start_idx in enumerate(range(0, n_test_samples, batch_size)):
        end_idx = min(start_idx + batch_size, n_test_samples)
        distances, _ = nn_model.kneighbors(X_test_pca_array[start_idx:end_idx])

        dist_nan = np.isnan(distances).sum()
        dist_inf = np.isinf(distances).sum()
        if dist_nan > 0 or dist_inf > 0:
            print(
                f"    ALERT: Test NN batch {i + 1} has {dist_nan} NaN, {dist_inf} inf"
            )

        test_distances_batch.append(distances)

    train_distances_nn = np.vstack(train_distances_batch)
    test_distances_nn = np.vstack(test_distances_batch)

    train_manifold_features[:, 4] = np.mean(train_distances_nn, axis=1)
    train_manifold_features[:, 5] = 1.0 / (
        train_manifold_features[:, 4] + 1e-6
    )

    test_manifold_features[:, 4] = np.mean(test_distances_nn, axis=1)
    test_manifold_features[:, 5] = 1.0 / (test_manifold_features[:, 4] + 1e-6)

    nn_time = time.perf_counter() - t2
    print(f"  Nearest neighbors completed: {nn_time:.1f}s")

    print("\nISOLATION FOREST ANALYSIS:")
    t3 = time.perf_counter()
    iso_forest = IsolationForest(
        n_estimators=30,
        max_samples=min(5000, sample_size),
        contamination=0.03,
        n_jobs=-1,
        random_state=42,
    )
    iso_forest.fit(X_sample)

    train_iso_scores = []
    train_iso_labels = []
    for i, start_idx in enumerate(range(0, n_train_samples, batch_size)):
        end_idx = min(start_idx + batch_size, n_train_samples)
        batch_scores = iso_forest.decision_function(
            X_train_pca_array[start_idx:end_idx]
        )
        batch_labels = (
            iso_forest.predict(X_train_pca_array[start_idx:end_idx]) == -1
        ).astype("float32")

        scores_nan = np.isnan(batch_scores).sum()
        scores_inf = np.isinf(batch_scores).sum()
        if scores_nan > 0 or scores_inf > 0:
            print(
                f"    ALERT: Train ISO batch {i + 1} has {scores_nan} NaN, {scores_inf} inf"
            )

        train_iso_scores.append(batch_scores)
        train_iso_labels.append(batch_labels)

    test_iso_scores = []
    test_iso_labels = []
    for i, start_idx in enumerate(range(0, n_test_samples, batch_size)):
        end_idx = min(start_idx + batch_size, n_test_samples)
        batch_scores = iso_forest.decision_function(
            X_test_pca_array[start_idx:end_idx]
        )
        batch_labels = (
            iso_forest.predict(X_test_pca_array[start_idx:end_idx]) == -1
        ).astype("float32")

        scores_nan = np.isnan(batch_scores).sum()
        scores_inf = np.isinf(batch_scores).sum()
        if scores_nan > 0 or scores_inf > 0:
            print(
                f"    ALERT: Test ISO batch {i + 1} has {scores_nan} NaN, {scores_inf} inf"
            )

        test_iso_scores.append(batch_scores)
        test_iso_labels.append(batch_labels)

    train_manifold_features[:, 6] = np.concatenate(train_iso_scores)
    train_manifold_features[:, 7] = np.concatenate(train_iso_labels)

    test_manifold_features[:, 6] = np.concatenate(test_iso_scores)
    test_manifold_features[:, 7] = np.concatenate(test_iso_labels)

    train_outliers = train_manifold_features[:, 7].sum()
    test_outliers = test_manifold_features[:, 7].sum()

    iso_time = time.perf_counter() - t3
    print(f"  Isolation forest completed: {iso_time:.1f}s")
    print(
        f"  Outliers detected - Train: {train_outliers:,} ({train_outliers / n_train_samples:.3f})"
    )
    print(
        f"  Outliers detected - Test: {test_outliers:,} ({test_outliers / n_test_samples:.3f})"
    )

    print("\nFEATURE ENGINEERING:")
    t4 = time.perf_counter()

    def engineer_features(
        manifold_features, train_quartiles_dict, is_train=True
    ):
        manifold_features[:, 8] = manifold_features[:, 3] / (
            manifold_features[:, 4] + 1e-6
        )
        manifold_features[:, 9] = (
            manifold_features[:, 5] * manifold_features[:, 6]
        )
        manifold_features[:, 10] = np.abs(manifold_features[:, 0]) + np.abs(
            manifold_features[:, 1]
        )

        for i in range(3):
            if is_train:
                quartiles = np.percentile(
                    manifold_features[:, i], [25, 50, 75]
                )
                train_quartiles_dict[i] = quartiles
            else:
                quartiles = train_quartiles_dict[i]
            manifold_features[:, 11 + i] = (
                np.digitize(manifold_features[:, i], quartiles) - 1
            )

        manifold_features[:, 14] = np.mean(
            manifold_features[:, [0, 1, 2]], axis=1
        )

        eng_nan = np.isnan(manifold_features).sum()
        eng_inf = np.isinf(manifold_features).sum()
        if eng_nan > 0 or eng_inf > 0:
            print(
                f"    ALERT: Engineered features have {eng_nan} NaN, {eng_inf} inf"
            )

        return manifold_features

    train_quartiles_dict = {}
    train_manifold_features = engineer_features(
        train_manifold_features, train_quartiles_dict, is_train=True
    )
    test_manifold_features = engineer_features(
        test_manifold_features, train_quartiles_dict, is_train=False
    )

    eng_time = time.perf_counter() - t4
    print(f"  Feature engineering completed: {eng_time:.1f}s")

    print("\nCREATING OUTPUT DATAFRAMES:")
    feature_names = [
        "umap_1",
        "umap_2",
        "umap_3",
        "umap_norm",
        "nn_avg_distance",
        "local_density",
        "isolation_score",
        "is_outlier",
        "umap_nn_ratio",
        "density_isolation",
        "umap_l1_norm",
        "umap_1_quartile",
        "umap_2_quartile",
        "umap_3_quartile",
        "umap_mean",
    ]

    train_manifold_df = pd.DataFrame(
        train_manifold_features,
        columns=feature_names,
        index=X_train_pca.index,
        dtype="float32",
    )
    test_manifold_df = pd.DataFrame(
        test_manifold_features,
        columns=feature_names,
        index=X_test_pca.index,
        dtype="float32",
    )

    print(f"  Train manifold shape: {train_manifold_df.shape}")
    print(f"  Test manifold shape: {test_manifold_df.shape}")

    final_train_nan = train_manifold_df.isnull().sum().sum()
    final_test_nan = test_manifold_df.isnull().sum().sum()
    final_train_inf = np.isinf(train_manifold_df).sum().sum()
    final_test_inf = np.isinf(test_manifold_df).sum().sum()

    print(
        f"  Raw output integrity - Train: {final_train_nan} NaN | {final_train_inf} inf"
    )
    print(
        f"  Raw output integrity - Test: {final_test_nan} NaN | {final_test_inf} inf"
    )

    print("\nOPTIMIZING DATA TYPES:")
    for df in [train_manifold_df, test_manifold_df]:
        df[
            [
                "is_outlier",
                "umap_1_quartile",
                "umap_2_quartile",
                "umap_3_quartile",
            ]
        ] = df[
            [
                "is_outlier",
                "umap_1_quartile",
                "umap_2_quartile",
                "umap_3_quartile",
            ]
        ].astype("int8")

    optimized_train_nan = train_manifold_df.isnull().sum().sum()
    optimized_test_nan = test_manifold_df.isnull().sum().sum()
    print(
        f"  Post-optimization integrity - Train: {optimized_train_nan} NaN | Test: {optimized_test_nan} NaN"
    )

    print("\nSTATISTICAL ANALYSIS:")
    train_stats_post = train_manifold_df.describe()
    print(
        f"  TSNE dimensions range: [{train_stats_post.loc['min', 'umap_1']:.4f}, {train_stats_post.loc['max', 'umap_3']:.4f}]"
    )
    print(
        f"  Distance features range: [{train_stats_post.loc['min', 'nn_avg_distance']:.4f}, {train_stats_post.loc['max', 'local_density']:.2f}]"
    )
    print(
        f"  Isolation score range: [{train_stats_post.loc['min', 'isolation_score']:.4f}, {train_stats_post.loc['max', 'isolation_score']:.4f}]"
    )

    train_memory_mb = train_manifold_df.memory_usage(deep=True).sum() / 1024**2
    test_memory_mb = test_manifold_df.memory_usage(deep=True).sum() / 1024**2
    total_memory = train_memory_mb + test_memory_mb
    memory_increase = total_memory - (
        train_memory_initial + test_memory_initial
    )
    total_time = time.perf_counter() - start_time

    print("\nMEMORY ANALYSIS:")
    print(f"  Train manifold memory: {train_memory_mb:.1f}MB")
    print(f"  Test manifold memory: {test_memory_mb:.1f}MB")
    print(f"  Total manifold memory: {total_memory:.1f}MB")
    print(f"  Memory increase: +{memory_increase:.1f}MB")
    print(f"  Available RAM: ~{6174 - total_memory:.0f}MB")

    print("\nTIMING BREAKDOWN:")
    print(f"  TSNE processing: {tsne_time:.1f}s")
    print(f"  NN processing: {nn_time:.1f}s")
    print(f"  Isolation processing: {iso_time:.1f}s")
    print(f"  Feature engineering: {eng_time:.1f}s")
    print(f"  Total processing time: {total_time:.1f}s")

    del (
        X_train_pca_array,
        X_test_pca_array,
        X_sample,
        train_tsne_full,
        test_tsne_full,
    )
    del (
        train_distances_nn,
        test_distances_nn,
        train_manifold_features,
        test_manifold_features,
    )
    del tsne_sample, train_tsne_features, test_tsne_features, X_sample_scaled
    del (
        train_distances_batch,
        test_distances_batch,
        train_iso_scores,
        train_iso_labels,
        test_iso_scores,
        test_iso_labels,
    )
    del scaler, knn_projector

    gc.collect()

    print("=" * 65)
    print("Manifold Features Generation: COMPLETED WITH SKLEARN TSNE FALLBACK")

    return {
        "train_manifold_features": train_manifold_df,
        "test_manifold_features": test_manifold_df,
        "models": {
            "tsne": tsne_reducer,
            "isolation_forest": iso_forest,
            "nn_model": nn_model,
        },
        "n_features": train_manifold_df.shape[1],
        "processing_time": total_time,
    }


def generate_isolation_forest_optimized(X_train_scaled, X_test_scaled):
    """
    Memory-efficient Isolation Forest with vectorized operations and full integrity monitoring.
    Args:
        X_train_scaled (pd.DataFrame): Scaled training features
        X_test_scaled (pd.DataFrame): Scaled test features
    Returns:
        dict: Dictionary containing isolation forest features and metadata
    """

    print(
        "Isolation Forest Features Generation with Full Integrity Monitoring..."
    )
    print("=" * 65)

    start_time = time.perf_counter()

    print("INITIAL INPUT VALIDATION:")
    print(f"Train scaled shape: {X_train_scaled.shape}")
    print(f"Test scaled shape: {X_test_scaled.shape}")
    print(
        f"Train scaled data type: {X_train_scaled.dtypes.value_counts().to_dict()}"
    )

    train_nan_count = X_train_scaled.isna().sum().sum()
    train_inf_count = np.isinf(X_train_scaled.values).sum()
    test_nan_count = X_test_scaled.isna().sum().sum()
    test_inf_count = np.isinf(X_test_scaled.values).sum()

    print(
        f"Initial integrity - Train: {train_nan_count} NaN | {train_inf_count} inf"
    )
    print(
        f"Initial integrity - Test: {test_nan_count} NaN | {test_inf_count} inf"
    )

    train_memory_mb = X_train_scaled.memory_usage(deep=True).sum() / 1024**2
    test_memory_mb = X_test_scaled.memory_usage(deep=True).sum() / 1024**2
    print(
        f"Initial memory - Train: {train_memory_mb:.1f}MB | Test: {test_memory_mb:.1f}MB"
    )

    print("\nDATA PREPARATION:")
    X_train_scaled_array = X_train_scaled.values.astype("float32", copy=False)
    X_test_scaled_array = X_test_scaled.values.astype("float32", copy=False)
    n_train_samples, n_features = X_train_scaled_array.shape
    n_test_samples = X_test_scaled_array.shape[0]

    array_train_nan = np.isnan(X_train_scaled_array).sum()
    array_train_inf = np.isinf(X_train_scaled_array).sum()
    array_test_nan = np.isnan(X_test_scaled_array).sum()
    array_test_inf = np.isinf(X_test_scaled_array).sum()

    print(
        f"Array conversion integrity - Train: {array_train_nan} NaN | {array_train_inf} inf"
    )
    print(
        f"Array conversion integrity - Test: {array_test_nan} NaN | {array_test_inf} inf"
    )

    contamination_rate = 0.05
    n_estimators = 100
    max_samples = min(5000, n_train_samples // 2)

    print(
        f"Configuration: {contamination_rate * 100}% contamination | {n_estimators} trees | {max_samples:,} max samples"
    )

    print("\nSAMPLING FOR MODEL FITTING:")
    sample_size = min(n_train_samples, 50000)
    np.random.seed(42)
    train_indices = np.random.choice(
        n_train_samples, sample_size, replace=False
    )
    X_train_sample = X_train_scaled_array[train_indices]

    sample_nan = np.isnan(X_train_sample).sum()
    sample_inf = np.isinf(X_train_sample).sum()
    print(f"Sample size for model fitting: {sample_size:,}")
    print(f"Sample integrity: {sample_nan} NaN | {sample_inf} inf")
    print(
        f"Sample statistics: mean={X_train_sample.mean():.4f}, std={X_train_sample.std():.4f}"
    )
    print(
        f"Sample range: [{X_train_sample.min():.4f}, {X_train_sample.max():.4f}]"
    )

    print("\nINITIALIZING OUTPUT ARRAYS:")
    anomaly_scores_train = np.empty(n_train_samples, dtype="float32")
    outlier_labels_train = np.empty(n_train_samples, dtype="int8")
    anomaly_scores_test = np.empty(n_test_samples, dtype="float32")
    outlier_labels_test = np.empty(n_test_samples, dtype="int8")

    train_array_memory = anomaly_scores_train.nbytes / 1024**2
    test_array_memory = anomaly_scores_test.nbytes / 1024**2
    print(
        f"Train output arrays: ({n_train_samples:,}, 2) ({train_array_memory:.1f}MB)"
    )
    print(
        f"Test output arrays: ({n_test_samples:,}, 2) ({test_array_memory:.1f}MB)"
    )

    print("\nISOLATION FOREST TRAINING:")
    iso_forest = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination_rate,
        random_state=42,
        n_jobs=-1,
        bootstrap=True,
        verbose=0,
    )

    training_start = time.perf_counter()
    iso_forest.fit(X_train_sample)
    training_time = time.perf_counter() - training_start
    print(f"Isolation forest training completed: {training_time:.1f}s")

    del X_train_sample

    def process_isolation_batch(
        data_array, n_samples, dataset_name, scores_array, labels_array
    ):
        print(f"\n{dataset_name.upper()} BATCH PROCESSING:")
        batch_size = 75000
        n_batches = (n_samples + batch_size - 1) // batch_size
        batch_start = time.perf_counter()

        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, n_samples)

            batch_scores = iso_forest.decision_function(
                data_array[start_idx:end_idx]
            )
            batch_labels = (
                iso_forest.predict(data_array[start_idx:end_idx]) == -1
            ).astype("int8")

            scores_array[start_idx:end_idx] = batch_scores
            labels_array[start_idx:end_idx] = batch_labels

            print(
                f"Processing {i + 1}/{n_batches} batches, {end_idx - start_idx:,} samples"
            )

        batch_time = time.perf_counter() - batch_start
        batch_nan = np.isnan(scores_array).sum()
        batch_inf = np.isinf(scores_array).sum()

        print(
            f"{dataset_name} batch integrity: {batch_nan} NaN | {batch_inf} inf"
        )
        print(f"{dataset_name} batch completed: {batch_time:.1f}s")

        return batch_time

    train_batch_time = process_isolation_batch(
        X_train_scaled_array,
        n_train_samples,
        "Train",
        anomaly_scores_train,
        outlier_labels_train,
    )
    test_batch_time = process_isolation_batch(
        X_test_scaled_array,
        n_test_samples,
        "Test",
        anomaly_scores_test,
        outlier_labels_test,
    )

    print("\nFEATURE ENGINEERING:")

    def engineer_isolation_features(
        anomaly_scores,
        outlier_labels,
        n_samples,
        index_ref,
        dataset_name,
        train_scores_ref,
    ):
        feature_start = time.perf_counter()
        anomaly_features = np.empty((n_samples, 8), dtype="float32")

        anomaly_features[:, 0] = anomaly_scores
        anomaly_features[:, 1] = outlier_labels.astype("float32")
        anomaly_features[:, 2] = np.abs(anomaly_scores)
        anomaly_features[:, 3] = (anomaly_scores > 0).astype("float32")
        anomaly_features[:, 4] = np.exp(anomaly_scores)

        train_score_percentiles = np.percentile(train_scores_ref, [25, 50, 75])
        anomaly_features[:, 5] = (
            np.digitize(anomaly_scores, train_score_percentiles) - 1
        )

        anomaly_features[:, 6] = anomaly_scores**2
        anomaly_features[:, 7] = np.tanh(anomaly_scores)

        feature_names = [
            "iso_score",
            "is_outlier",
            "iso_abs_score",
            "is_positive_score",
            "iso_exp_score",
            "iso_score_quartile",
            "iso_score_sq",
            "iso_score_tanh",
        ]

        raw_nan = np.isnan(anomaly_features).sum()
        raw_inf = np.isinf(anomaly_features).sum()
        print(
            f"Raw {dataset_name} features integrity: {raw_nan} NaN | {raw_inf} inf"
        )

        iso_df = pd.DataFrame(
            anomaly_features,
            columns=feature_names,
            index=index_ref,
            dtype="float32",
        )

        feature_time = time.perf_counter() - feature_start
        print(
            f"Feature engineering {dataset_name} completed: {feature_time:.1f}s"
        )

        return iso_df

    train_iso_df = engineer_isolation_features(
        anomaly_scores_train,
        outlier_labels_train,
        n_train_samples,
        X_train_scaled.index,
        "train",
        anomaly_scores_train,
    )
    test_iso_df = engineer_isolation_features(
        anomaly_scores_test,
        outlier_labels_test,
        n_test_samples,
        X_test_scaled.index,
        "test",
        anomaly_scores_train,
    )

    print("\nOPTIMIZING DATA TYPES:")
    train_iso_df[["is_outlier", "is_positive_score", "iso_score_quartile"]] = (
        train_iso_df[
            ["is_outlier", "is_positive_score", "iso_score_quartile"]
        ].astype("int8")
    )
    test_iso_df[["is_outlier", "is_positive_score", "iso_score_quartile"]] = (
        test_iso_df[
            ["is_outlier", "is_positive_score", "iso_score_quartile"]
        ].astype("int8")
    )

    final_train_nan = train_iso_df.isna().sum().sum()
    final_test_nan = test_iso_df.isna().sum().sum()
    print(
        f"Post-optimization integrity - Train: {final_train_nan} NaN | Test: {final_test_nan} NaN"
    )

    print("\nSTATISTICAL ANALYSIS:")
    train_outliers_detected = outlier_labels_train.sum()
    test_outliers_detected = outlier_labels_test.sum()
    train_outlier_rate = train_outliers_detected / n_train_samples
    test_outlier_rate = test_outliers_detected / n_test_samples

    print(
        f"Outliers detected - Train: {train_outliers_detected:,} ({train_outlier_rate:.3f})"
    )
    print(
        f"Outliers detected - Test: {test_outliers_detected:,} ({test_outlier_rate:.3f})"
    )
    print(
        f"Isolation score range: [{anomaly_scores_train.min():.4f}, {anomaly_scores_train.max():.4f}]"
    )
    print("Feature statistics:")
    for col in train_iso_df.columns:
        col_min = train_iso_df[col].min()
        col_max = train_iso_df[col].max()
        print(f"  {col}: [{col_min:.4f}, {col_max:.4f}]")

    print("\nMEMORY ANALYSIS:")
    final_train_memory = train_iso_df.memory_usage(deep=True).sum() / 1024**2
    final_test_memory = test_iso_df.memory_usage(deep=True).sum() / 1024**2
    total_memory = final_train_memory + final_test_memory
    memory_change = total_memory - (train_memory_mb + test_memory_mb)

    print(f"Train isolation memory: {final_train_memory:.1f}MB")
    print(f"Test isolation memory: {final_test_memory:.1f}MB")
    print(f"Total isolation memory: {total_memory:.1f}MB")
    print(f"Memory change: {memory_change:+.1f}MB")

    available_ram = 6144 - total_memory
    print(f"Available RAM: ~{available_ram:.0f}MB")

    print("\nTIMING BREAKDOWN:")
    print(f"Model training: {training_time:.1f}s")
    print(f"Train processing: {train_batch_time:.1f}s")
    print(f"Test processing: {test_batch_time:.1f}s")

    total_time = time.perf_counter() - start_time
    print(f"Total processing time: {total_time:.1f}s")

    del X_train_scaled_array, X_test_scaled_array
    del (
        anomaly_scores_train,
        outlier_labels_train,
        anomaly_scores_test,
        outlier_labels_test,
    )

    gc.collect()

    print("=" * 65)
    print(
        "Isolation Forest Features Generation: COMPLETED WITH FULL INTEGRITY VALIDATION"
    )

    return {
        "train_isolation_features": train_iso_df,
        "test_isolation_features": test_iso_df,
        "model": iso_forest,
        "train_outlier_rate": train_outlier_rate,
        "test_outlier_rate": test_outlier_rate,
        "processing_time": total_time,
    }


def generate_interaction_features_optimized(
    X_train_pca,
    X_train_clustering,
    X_train_manifold,
    X_test_pca,
    X_test_clustering,
    X_test_manifold,
):
    """
    Optimized feature interactions with vectorized operations and full integrity monitoring.
    Args:
        X_train_pca (pd.DataFrame): Training PCA features
        X_train_clustering (pd.DataFrame): Training clustering features
        X_train_manifold (pd.DataFrame): Training manifold features
        X_test_pca (pd.DataFrame): Test PCA features
        X_test_clustering (pd.DataFrame): Test clustering features
        X_test_manifold (pd.DataFrame): Test manifold features
    Returns:
        tuple: Training and test interaction features DataFrames
    """

    print("Interaction Features Generation with Full Integrity Monitoring...")
    print("=" * 65)

    start_time = time.perf_counter()

    print("INITIAL INPUT VALIDATION:")
    print(f"Train PCA shape: {X_train_pca.shape}")
    print(f"Train Clustering shape: {X_train_clustering.shape}")
    print(f"Train Manifold shape: {X_train_manifold.shape}")
    print(f"Test PCA shape: {X_test_pca.shape}")
    print(f"Test Clustering shape: {X_test_clustering.shape}")
    print(f"Test Manifold shape: {X_test_manifold.shape}")

    train_pca_nan = X_train_pca.isna().sum().sum()
    train_clustering_nan = X_train_clustering.isna().sum().sum()
    train_manifold_nan = X_train_manifold.isna().sum().sum()
    test_pca_nan = X_test_pca.isna().sum().sum()
    test_clustering_nan = X_test_clustering.isna().sum().sum()
    test_manifold_nan = X_test_manifold.isna().sum().sum()

    print(f"Initial integrity - Train PCA: {train_pca_nan} NaN")
    print(f"Initial integrity - Train Clustering: {train_clustering_nan} NaN")
    print(f"Initial integrity - Train Manifold: {train_manifold_nan} NaN")
    print(f"Initial integrity - Test PCA: {test_pca_nan} NaN")
    print(f"Initial integrity - Test Clustering: {test_clustering_nan} NaN")
    print(f"Initial integrity - Test Manifold: {test_manifold_nan} NaN")

    train_pca_memory = X_train_pca.memory_usage(deep=True).sum() / 1024**2
    train_clustering_memory = (
        X_train_clustering.memory_usage(deep=True).sum() / 1024**2
    )
    train_manifold_memory = (
        X_train_manifold.memory_usage(deep=True).sum() / 1024**2
    )
    total_input_memory = (
        train_pca_memory + train_clustering_memory + train_manifold_memory
    )

    print(f"Initial memory - Train PCA: {train_pca_memory:.1f}MB")
    print(
        f"Initial memory - Train Clustering: {train_clustering_memory:.1f}MB"
    )
    print(f"Initial memory - Train Manifold: {train_manifold_memory:.1f}MB")
    print(f"Total input memory: {total_input_memory:.1f}MB")

    print("\nDATA PREPARATION:")
    train_pca_arr = X_train_pca.iloc[:, :15].values.astype(
        "float32", copy=False
    )
    train_clustering_arr = X_train_clustering.values.astype(
        "float32", copy=False
    )
    train_manifold_arr = X_train_manifold.iloc[:, :8].values.astype(
        "float32", copy=False
    )

    test_pca_arr = X_test_pca.iloc[:, :15].values.astype("float32", copy=False)
    test_clustering_arr = X_test_clustering.values.astype(
        "float32", copy=False
    )
    test_manifold_arr = X_test_manifold.iloc[:, :8].values.astype(
        "float32", copy=False
    )

    n_train_samples = len(train_pca_arr)
    n_test_samples = len(test_pca_arr)
    n_interactions = 65

    array_train_pca_nan = np.isnan(train_pca_arr).sum()
    array_train_clustering_nan = np.isnan(train_clustering_arr).sum()
    array_train_manifold_nan = np.isnan(train_manifold_arr).sum()
    array_test_pca_nan = np.isnan(test_pca_arr).sum()
    array_test_clustering_nan = np.isnan(test_clustering_arr).sum()
    array_test_manifold_nan = np.isnan(test_manifold_arr).sum()

    print(f"Array conversion integrity - Train PCA: {array_train_pca_nan} NaN")
    print(
        f"Array conversion integrity - Train Clustering: {array_train_clustering_nan} NaN"
    )
    print(
        f"Array conversion integrity - Train Manifold: {array_train_manifold_nan} NaN"
    )
    print(f"Array conversion integrity - Test PCA: {array_test_pca_nan} NaN")
    print(
        f"Array conversion integrity - Test Clustering: {array_test_clustering_nan} NaN"
    )
    print(
        f"Array conversion integrity - Test Manifold: {array_test_manifold_nan} NaN"
    )

    print(f"Interaction target count: {n_interactions} features")

    print("\nINITIALIZING OUTPUT ARRAYS:")
    train_interactions_memory = (
        n_train_samples * n_interactions * 4
    ) / 1024**2
    test_interactions_memory = (n_test_samples * n_interactions * 4) / 1024**2

    print(
        f"Train interaction array: ({n_train_samples:,}, {n_interactions}) ({train_interactions_memory:.1f}MB)"
    )
    print(
        f"Test interaction array: ({n_test_samples:,}, {n_interactions}) ({test_interactions_memory:.1f}MB)"
    )

    def generate_interactions_for_dataset(
        pca_arr,
        clustering_arr,
        manifold_arr,
        n_samples,
        dataset_name,
        train_stats=None,
    ):
        print(f"\n{dataset_name.upper()} INTERACTION PROCESSING:")
        interactions = np.empty((n_samples, n_interactions), dtype="float32")
        feature_names = []
        idx = 0

        pca_core = pca_arr[:, :4]
        cluster_core = clustering_arr[:, [0, 1, 3, 4]]
        manifold_core = manifold_arr[:, [0, 1, 3, 4]]

        print(
            f"Core arrays - PCA: {pca_core.shape} | Cluster: {cluster_core.shape} | Manifold: {manifold_core.shape}"
        )

        interaction_start = time.perf_counter()

        for i in range(4):
            for j in range(4):
                interactions[:, idx] = pca_core[:, i] * cluster_core[:, j]
                feature_names.append(f"PCA{i + 1}_x_C{j}")
                idx += 1

        for i in range(2):
            for j in range(4):
                interactions[:, idx] = pca_core[:, i] * manifold_core[:, j]
                feature_names.append(f"PCA{i + 1}_x_M{j}")
                idx += 1

        distance_cols = clustering_arr[:, [3, 4, 7, 8]]
        for i in range(3):
            interactions[:, idx] = distance_cols[:, i] / (
                distance_cols[:, i + 1] + 1e-6
            )
            feature_names.append(f"dist_ratio_{i}")
            idx += 1

        key_features = [
            pca_arr[:, 0],
            pca_arr[:, 1],
            manifold_arr[:, 3],
            clustering_arr[:, 4],
        ]
        key_names = ["PCA1", "PCA2", "M_norm", "C_norm"]

        for feat, name in zip(key_features, key_names):
            interactions[:, idx] = feat**2
            feature_names.append(f"{name}_sq")
            idx += 1

            interactions[:, idx] = np.cbrt(feat)
            feature_names.append(f"{name}_cbrt")
            idx += 1

        interactions[:, idx] = np.sum(pca_core, axis=1)
        feature_names.append("PCA_sum")
        idx += 1

        interactions[:, idx] = np.mean(pca_core, axis=1)
        feature_names.append("PCA_mean")
        idx += 1

        current_std = np.std(pca_core, axis=1)
        if train_stats is not None:
            current_std = np.where(
                current_std == 0, train_stats["pca_std_fill"], current_std
            )
        interactions[:, idx] = current_std
        feature_names.append("PCA_std")
        idx += 1

        interactions[:, idx] = np.sum(manifold_core, axis=1)
        feature_names.append("M_sum")
        idx += 1

        current_std = np.std(manifold_core, axis=1)
        if train_stats is not None:
            current_std = np.where(
                current_std == 0, train_stats["manifold_std_fill"], current_std
            )
        interactions[:, idx] = current_std
        feature_names.append("M_std")
        idx += 1

        interactions[:, idx] = (
            pca_arr[:, 0] * manifold_arr[:, 0] * clustering_arr[:, 0]
        )
        feature_names.append("triple_product")
        idx += 1

        interactions[:, idx] = np.linalg.norm(pca_core[:, :3], axis=1)
        feature_names.append("PCA_l2_norm")
        idx += 1

        interactions[:, idx] = np.linalg.norm(manifold_core[:, :3], axis=1)
        feature_names.append("M_l2_norm")
        idx += 1

        interactions[:, idx] = (pca_arr[:, 0] > 0) * (manifold_arr[:, 0] > 0)
        feature_names.append("pos_interaction")
        idx += 1

        while idx < n_interactions:
            i, j = divmod(idx - 57, 4)
            if i < len(pca_core[0]) and j < len(manifold_core[0]):
                interactions[:, idx] = pca_core[:, i] + manifold_core[:, j]
                feature_names.append(f"PCA{i + 1}_plus_M{j}")
            else:
                interactions[:, idx] = np.zeros(n_samples, dtype="float32")
                feature_names.append(f"zero_pad_{idx}")
            idx += 1

        raw_nan = np.isnan(interactions).sum()
        raw_inf = np.isinf(interactions).sum()
        print(f"Pre-cleanup integrity: {raw_nan} NaN | {raw_inf} inf")

        inf_mask = ~np.isfinite(interactions)
        if inf_mask.any():
            interactions[inf_mask] = 0.0

        final_nan = np.isnan(interactions).sum()
        final_inf = np.isinf(interactions).sum()
        print(f"Post-cleanup integrity: {final_nan} NaN | {final_inf} inf")

        interaction_time = time.perf_counter() - interaction_start
        print(
            f"{dataset_name} interaction generation completed: {interaction_time:.1f}s"
        )

        return interactions, feature_names

    print("GENERATING TRAIN INTERACTIONS:")
    train_interactions, feature_names = generate_interactions_for_dataset(
        train_pca_arr,
        train_clustering_arr,
        train_manifold_arr,
        n_train_samples,
        "Train",
    )

    train_stats = {
        "pca_std_fill": np.mean(np.std(train_pca_arr[:, :4], axis=1)),
        "manifold_std_fill": np.mean(
            np.std(train_manifold_arr[:, [0, 1, 3, 4]], axis=1)
        ),
    }
    print(
        f"Training statistics computed - PCA std fill: {train_stats['pca_std_fill']:.4f} | Manifold std fill: {train_stats['manifold_std_fill']:.4f}"
    )

    print("\nGENERATING TEST INTERACTIONS:")
    test_interactions, _ = generate_interactions_for_dataset(
        test_pca_arr,
        test_clustering_arr,
        test_manifold_arr,
        n_test_samples,
        "Test",
        train_stats,
    )

    print("\nCREATING OUTPUT DATAFRAMES:")
    train_final_df = pd.DataFrame(
        train_interactions,
        columns=feature_names[:n_interactions],
        index=X_train_pca.index,
        dtype="float32",
    )

    test_final_df = pd.DataFrame(
        test_interactions,
        columns=feature_names[:n_interactions],
        index=X_test_pca.index,
        dtype="float32",
    )

    df_train_nan = train_final_df.isna().sum().sum()
    df_test_nan = test_final_df.isna().sum().sum()
    print(
        f"DataFrame integrity - Train: {df_train_nan} NaN | Test: {df_test_nan} NaN"
    )

    print("\nSTATISTICAL ANALYSIS:")
    print(
        f"Generated interaction features: {len(feature_names[:n_interactions])}"
    )
    print(f"Train interactions shape: {train_final_df.shape}")
    print(f"Test interactions shape: {test_final_df.shape}")

    print("Feature statistics sample:")
    for col in feature_names[:5]:
        col_min = train_final_df[col].min()
        col_max = train_final_df[col].max()
        col_mean = train_final_df[col].mean()
        print(f"  {col}: [{col_min:.4f}, {col_max:.4f}] mean={col_mean:.4f}")

    print("\nMEMORY ANALYSIS:")
    train_memory_mb = train_final_df.memory_usage(deep=True).sum() / 1024**2
    test_memory_mb = test_final_df.memory_usage(deep=True).sum() / 1024**2
    total_memory = train_memory_mb + test_memory_mb
    memory_change = total_memory - total_input_memory

    print(f"Train interaction memory: {train_memory_mb:.1f}MB")
    print(f"Test interaction memory: {test_memory_mb:.1f}MB")
    print(f"Total interaction memory: {total_memory:.1f}MB")
    print(f"Memory change: {memory_change:+.1f}MB")

    available_ram = 6144 - total_memory
    print(f"Available RAM: ~{available_ram:.0f}MB")

    total_time = time.perf_counter() - start_time
    print(f"\nTotal processing time: {total_time:.1f}s")

    print("=" * 65)
    print(
        "Interaction Features Generation: COMPLETED WITH FULL INTEGRITY VALIDATION"
    )

    return train_final_df, test_final_df


def evaluate_engineered_features(
    train_df,
    feature_prefixes=None,
    sample_size=50000,
    n_estimators=100,
    random_state=42,
):
    """Comprehensive quality assessment of unsupervised features vs original features."""

    print("Evaluating Engineered Features Quality...")
    print("=" * 50)

    start_time = time.time()

    if feature_prefixes is None:
        feature_prefixes = [
            "base_features",
            "pca_features",
            "clustering_features",
            "manifold_features",
            "isolation_features",
            "interaction_features",
        ]

    X_train = train_df.drop("TARGET", axis=1)
    y_train = train_df["TARGET"]

    print(f"Total columns available: {len(X_train.columns)}")
    print(f"Sample column names: {list(X_train.columns[:10])}")

    quality_metrics = {}
    found_prefixes = False

    for prefix in feature_prefixes:
        prefix_cols = [
            col for col in X_train.columns if col.startswith(prefix)
        ]
        if prefix_cols:
            found_prefixes = True
            break

    if not found_prefixes:
        print(
            "WARNING: No prefixed features found - analyzing all features as single group"
        )

        feature_name_mapping = {}
        clean_features = []
        used_names = set()

        for i, feature in enumerate(X_train.columns):
            clean_name = "".join(
                c if c.isalnum() else "_" for c in str(feature)
            )
            clean_name = re.sub(r"_{2,}", "_", clean_name)
            clean_name = clean_name.strip("_")

            if not clean_name or clean_name in used_names:
                clean_name = f"feature_{i}"

            while clean_name in used_names:
                clean_name = f"{clean_name}_{len(used_names)}"

            used_names.add(clean_name)
            feature_name_mapping[feature] = clean_name
            clean_features.append(clean_name)

        X_clean = X_train.copy()
        X_clean.columns = clean_features

        sample_size_final = min(sample_size, len(X_clean))
        if sample_size_final < len(X_clean):
            sample_idx = np.random.choice(
                len(X_clean), sample_size_final, replace=False
            )
            X_sample = X_clean.iloc[sample_idx]
            y_sample = y_train.iloc[sample_idx]
        else:
            X_sample = X_clean
            y_sample = y_train

        lgb_model = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            verbose=-1,
            objective="binary",
            metric="auc",
        )
        lgb_model.fit(X_sample, y_sample)

        quality_metrics["all_features"] = {
            "count": len(X_train.columns),
            "avg_variance": X_train.var().mean(),
            "avg_null_ratio": X_train.isnull().mean().mean(),
            "avg_unique_ratio": (X_train.nunique() / len(X_train)).mean(),
            "avg_importance": lgb_model.feature_importances_.mean(),
            "top_importance": lgb_model.feature_importances_.max(),
            "memory_mb": X_train.memory_usage(deep=True).sum() / 1024**2,
        }

        print("ALL FEATURES:")
        print(
            f"  Features: {len(X_train.columns)} | Memory: {quality_metrics['all_features']['memory_mb']:.1f}MB"
        )
        print(
            f"  Variance: {quality_metrics['all_features']['avg_variance']:.4f} | Nulls: {quality_metrics['all_features']['avg_null_ratio']:.3f}"
        )
        print(
            f"  Uniqueness: {quality_metrics['all_features']['avg_unique_ratio']:.3f} | Importance: {quality_metrics['all_features']['avg_importance']:.4f}"
        )

    else:
        for prefix in feature_prefixes:
            prefix_cols = [
                col for col in X_train.columns if col.startswith(prefix)
            ]
            if not prefix_cols:
                continue

            X_subset = X_train[prefix_cols]

            clean_cols = []
            for col in prefix_cols:
                clean_col = "".join(
                    c if c.isalnum() else "_" for c in str(col)
                )
                clean_col = re.sub(r"_{2,}", "_", clean_col).strip("_")
                clean_cols.append(clean_col)

            X_subset_clean = X_subset.copy()
            X_subset_clean.columns = clean_cols

            variance_scores = X_subset.var()
            null_ratios = X_subset.isnull().mean()
            unique_ratios = X_subset.nunique() / len(X_subset)

            lgb_model = lgb.LGBMClassifier(
                n_estimators=n_estimators,
                random_state=random_state,
                verbose=-1,
                objective="binary",
                metric="auc",
            )
            lgb_model.fit(X_subset_clean, y_train)
            importance_scores = lgb_model.feature_importances_

            quality_metrics[prefix] = {
                "count": len(prefix_cols),
                "avg_variance": variance_scores.mean(),
                "avg_null_ratio": null_ratios.mean(),
                "avg_unique_ratio": unique_ratios.mean(),
                "avg_importance": importance_scores.mean(),
                "top_importance": importance_scores.max(),
                "memory_mb": X_subset.memory_usage(deep=True).sum() / 1024**2,
            }

            print(f"{prefix.replace('_features', '').upper()}:")
            print(
                f"  Features: {len(prefix_cols)} | Memory: {quality_metrics[prefix]['memory_mb']:.1f}MB"
            )
            print(
                f"  Variance: {quality_metrics[prefix]['avg_variance']:.4f} | Nulls: {quality_metrics[prefix]['avg_null_ratio']:.3f}"
            )
            print(
                f"  Uniqueness: {quality_metrics[prefix]['avg_unique_ratio']:.3f} | Importance: {quality_metrics[prefix]['avg_importance']:.4f}"
            )

    best_feature_type = max(
        quality_metrics.keys(),
        key=lambda x: quality_metrics[x]["avg_importance"],
    )
    total_features = sum(
        [metrics["count"] for metrics in quality_metrics.values()]
    )

    evaluation_time = time.time() - start_time

    print("=" * 50)
    print(
        f"Total Features: {total_features} | Best Type: {best_feature_type.replace('_features', '').upper()}"
    )
    print(f"Evaluation Time: {evaluation_time:.2f}s")
    print("Feature Quality: ASSESSED")

    return quality_metrics

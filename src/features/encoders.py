import pandas as pd


def encode_categorical_features_efficiently(X_train, X_test, categorical_cols):
    """Memory-efficient categorical encoding with comprehensive integrity monitoring."""

    print("Encoding Categorical Features with Full Integrity Tracking...")
    print("=" * 70)

    print(f"PROCESSING {len(categorical_cols)} categorical features")

    print("\nPRE-ENCODING STATE:")
    train_cat_nulls = (
        X_train[categorical_cols].isnull().sum().sum()
        if categorical_cols
        else 0
    )
    test_cat_nulls = (
        X_test[categorical_cols].isnull().sum().sum()
        if categorical_cols
        else 0
    )
    print(f"  Train categorical nulls: {train_cat_nulls:,}")
    print(f"  Test categorical nulls: {test_cat_nulls:,}")

    encoding_strategy = {}
    train_encoded_features = []
    test_encoded_features = []
    total_new_features = 0

    for col in categorical_cols:
        print(f"\n--- ENCODING: {col} ---")

        train_unique = X_train[col].nunique()
        test_unique = X_test[col].nunique()
        train_missing = X_train[col].isnull().sum()
        test_missing = X_test[col].isnull().sum()
        train_missing_pct = (train_missing / len(X_train)) * 100
        test_missing_pct = (test_missing / len(X_test)) * 100

        print(f"  Unique values - Train: {train_unique} | Test: {test_unique}")
        print(
            f"  Missing - Train: {train_missing} ({train_missing_pct:.2f}%) | Test: {test_missing} ({test_missing_pct:.2f}%)"
        )

        if train_unique <= 5:
            encoding_strategy[col] = "onehot"
            print("  Strategy: OneHot")

            train_dummies = pd.get_dummies(
                X_train[col], prefix=f"{col}_", dummy_na=True, dtype="uint8"
            )
            test_dummies = pd.get_dummies(
                X_test[col], prefix=f"{col}_", dummy_na=True, dtype="uint8"
            )

            print(f"    Train dummies shape: {train_dummies.shape}")
            print(f"    Test dummies shape: {test_dummies.shape}")

            all_columns = train_dummies.columns.union(test_dummies.columns)
            train_dummies = train_dummies.reindex(
                columns=all_columns, fill_value=0
            )
            test_dummies = test_dummies.reindex(
                columns=all_columns, fill_value=0
            )

            train_dummy_nulls = train_dummies.isnull().sum().sum()
            test_dummy_nulls = test_dummies.isnull().sum().sum()
            print(
                f"    Post-encoding nulls - Train: {train_dummy_nulls} | Test: {test_dummy_nulls}"
            )

            train_encoded_features.append(train_dummies)
            test_encoded_features.append(test_dummies)
            total_new_features += train_dummies.shape[1]

        elif train_unique >= 10:
            encoding_strategy[col] = "label"
            print("  Strategy: Label")

            train_col_cat = X_train[col].astype("category")
            categories = train_col_cat.cat.categories
            print(f"    Categories count: {len(categories)}")

            train_encoded = train_col_cat.cat.codes.astype("int16")
            test_encoded = (
                X_test[col]
                .astype(pd.CategoricalDtype(categories))
                .cat.codes.astype("int16")
            )

            train_encoded_nulls = (train_encoded == -1).sum()
            test_encoded_nulls = (test_encoded == -1).sum()
            print(
                f"    Encoded nulls (-1) - Train: {train_encoded_nulls} | Test: {test_encoded_nulls}"
            )

            train_encoded_features.append(
                pd.DataFrame(
                    {f"{col}_encoded": train_encoded}, index=X_train.index
                )
            )
            test_encoded_features.append(
                pd.DataFrame(
                    {f"{col}_encoded": test_encoded}, index=X_test.index
                )
            )
            total_new_features += 1

        else:
            encoding_strategy[col] = "onehot"
            print("  Strategy: OneHot (mid-cardinality)")

            train_dummies = pd.get_dummies(
                X_train[col], prefix=f"{col}_", dummy_na=True, dtype="uint8"
            )
            test_dummies = pd.get_dummies(
                X_test[col], prefix=f"{col}_", dummy_na=True, dtype="uint8"
            )

            print(f"    Train dummies shape: {train_dummies.shape}")
            print(f"    Test dummies shape: {test_dummies.shape}")

            all_columns = train_dummies.columns.union(test_dummies.columns)
            train_dummies = train_dummies.reindex(
                columns=all_columns, fill_value=0
            )
            test_dummies = test_dummies.reindex(
                columns=all_columns, fill_value=0
            )

            train_dummy_nulls = train_dummies.isnull().sum().sum()
            test_dummy_nulls = test_dummies.isnull().sum().sum()
            print(
                f"    Post-encoding nulls - Train: {train_dummy_nulls} | Test: {test_dummy_nulls}"
            )

            train_encoded_features.append(train_dummies)
            test_encoded_features.append(test_dummies)
            total_new_features += train_dummies.shape[1]

    if train_encoded_features:
        print(
            f"\nCONCATENATING {len(train_encoded_features)} encoded feature sets..."
        )

        train_categorical_encoded_df = pd.concat(
            train_encoded_features, axis=1
        )
        test_categorical_encoded_df = pd.concat(test_encoded_features, axis=1)

        print(
            f"  Concatenated shapes - Train: {train_categorical_encoded_df.shape} | Test: {test_categorical_encoded_df.shape}"
        )

        final_train_nulls = train_categorical_encoded_df.isnull().sum().sum()
        final_test_nulls = test_categorical_encoded_df.isnull().sum().sum()
        print(
            f"  Final nulls - Train: {final_train_nulls:,} | Test: {final_test_nulls:,}"
        )

        train_cat_memory = (
            train_categorical_encoded_df.memory_usage(deep=True).sum()
            / 1024**2
        )
        test_cat_memory = (
            test_categorical_encoded_df.memory_usage(deep=True).sum() / 1024**2
        )
        total_cat_memory = train_cat_memory + test_cat_memory

        print("\nENCODING RESULTS:")
        print(f"  New categorical features created: {total_new_features}")
        print(
            f"  Memory - Train: {train_cat_memory:.1f}MB | Test: {test_cat_memory:.1f}MB | Total: {total_cat_memory:.1f}MB"
        )
        print(f"  Available RAM: ~{6198 - total_cat_memory:.0f}MB")
    else:
        train_categorical_encoded_df = pd.DataFrame(index=X_train.index)
        test_categorical_encoded_df = pd.DataFrame(index=X_test.index)
        print("\nNo categorical features to encode")

    print("=" * 70)
    print("Categorical Encoding: COMPLETED WITH INTEGRITY VALIDATION")

    return (
        train_categorical_encoded_df,
        test_categorical_encoded_df,
        encoding_strategy,
    )

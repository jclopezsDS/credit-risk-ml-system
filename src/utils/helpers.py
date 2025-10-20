import math
import time

import psutil


def calculate_memory_allocation_strategy(
    train_df, test_df, priority_categories
):
    """Calculate optimal memory allocation strategy for efficient batch imputation."""

    print("Calculating Memory Allocation Strategy...")
    print("=" * 55)

    start_time = time.time()
    current_memory = psutil.virtual_memory()

    train_memory = train_df.memory_usage(deep=True).sum() / 1024**3
    test_memory = test_df.memory_usage(deep=True).sum() / 1024**3
    total_data_memory = train_memory + test_memory

    available_memory = (current_memory.available / 1024**3) * 0.7
    safe_memory_limit = available_memory * 0.8

    print("Current Memory Status:")
    print(f"  Available RAM: {current_memory.available / 1024**3:.1f} GB")
    print(f"  TRAIN dataset: {train_memory:.2f} GB")
    print(f"  TEST dataset: {test_memory:.2f} GB")
    print(f"  Total data: {total_data_memory:.2f} GB")
    print(f"  Safe limit: {safe_memory_limit:.1f} GB")

    tier_memory_requirements = {}
    batch_strategies = {}

    for tier_name, features_list in priority_categories.items():
        if not features_list:
            continue

        feature_names = [f["feature"] for f in features_list]

        tier_train_memory = 0
        tier_test_memory = 0

        for feature in feature_names:
            if feature in train_df.columns:
                tier_train_memory += (
                    train_df[feature].memory_usage(deep=True) / 1024**3
                )
            if feature in test_df.columns:
                tier_test_memory += (
                    test_df[feature].memory_usage(deep=True) / 1024**3
                )

        tier_total_memory = tier_train_memory + tier_test_memory

        if tier_name == "tier_3_predictive_advanced":
            overhead_multiplier = 4.0
        elif tier_name == "tier_2_statistical_simple":
            overhead_multiplier = 1.5
        elif tier_name == "tier_1_business_logic":
            overhead_multiplier = 1.2
        else:
            overhead_multiplier = 1.0

        estimated_peak_memory = tier_total_memory * overhead_multiplier

        if estimated_peak_memory > safe_memory_limit:
            optimal_batch_size = max(
                1,
                int(
                    (safe_memory_limit / estimated_peak_memory)
                    * len(feature_names)
                ),
            )
            num_batches = math.ceil(len(feature_names) / optimal_batch_size)
            batch_strategy = "batch_processing"
        else:
            optimal_batch_size = len(feature_names)
            num_batches = 1
            batch_strategy = "single_batch"

        tier_memory_requirements[tier_name] = {
            "features_count": len(feature_names),
            "train_memory_gb": tier_train_memory,
            "test_memory_gb": tier_test_memory,
            "total_memory_gb": tier_total_memory,
            "estimated_peak_gb": estimated_peak_memory,
            "batch_strategy": batch_strategy,
            "optimal_batch_size": optimal_batch_size,
            "num_batches": num_batches,
            "overhead_multiplier": overhead_multiplier,
        }

        batch_strategies[tier_name] = {
            "batch_size": optimal_batch_size,
            "num_batches": num_batches,
            "strategy": batch_strategy,
        }

        print(f"{tier_name.upper().replace('_', ' ')}:")
        print(
            f"  Features: {len(feature_names)} | Memory: {tier_total_memory:.3f} GB"
        )
        print(
            f"  Peak estimate: {estimated_peak_memory:.2f} GB | Strategy: {batch_strategy}"
        )
        print(f"  Batches: {num_batches} × {optimal_batch_size} features")

    processing_order = [
        "tier_1_business_logic",
        "tier_2_statistical_simple",
        "tier_3_predictive_advanced",
        "tier_4_strategic_preserve",
    ]

    total_estimated_time = 0
    for tier in processing_order:
        if tier in tier_memory_requirements:
            features_count = tier_memory_requirements[tier]["features_count"]
            num_batches = tier_memory_requirements[tier]["num_batches"]

            if tier == "tier_1_business_logic":
                time_per_feature = 0.05
            elif tier == "tier_2_statistical_simple":
                time_per_feature = 0.1
            elif tier == "tier_3_predictive_advanced":
                time_per_feature = 2.5
            else:
                time_per_feature = 0.02

            tier_time = (
                features_count
                * time_per_feature
                * (1 + 0.3 * (num_batches - 1))
            )
            total_estimated_time += tier_time

    gc_frequency = max(1, int(total_data_memory / 0.5))

    allocation_time = time.time() - start_time

    print("=" * 55)
    print("ALLOCATION STRATEGY SUMMARY:")
    print(
        f"Processing order: {' → '.join([t.split('_')[1].upper() for t in processing_order])}"
    )
    print(f"Total estimated time: {total_estimated_time / 60:.1f} minutes")
    print(
        f"Memory efficiency: {(total_data_memory / safe_memory_limit) * 100:.1f}% of safe limit"
    )
    print(f"GC frequency: Every {gc_frequency} features")
    print(f"Strategy calculation time: {allocation_time:.2f}s")
    print("Memory Allocation Strategy: COMPLETED")

    return {
        "tier_memory_requirements": tier_memory_requirements,
        "batch_strategies": batch_strategies,
        "processing_order": processing_order,
        "memory_stats": {
            "available_gb": current_memory.available / 1024**3,
            "safe_limit_gb": safe_memory_limit,
            "total_data_gb": total_data_memory,
        },
        "estimated_total_time_minutes": total_estimated_time / 60,
        "gc_frequency": gc_frequency,
    }

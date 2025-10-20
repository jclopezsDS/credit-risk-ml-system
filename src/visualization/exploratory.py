import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import psutil
import seaborn as sns
from plotly.subplots import make_subplots


def plot_binary_features_by_target(
    df, binary_vars, target_col="TARGET", fontsize=14
):
    """
    Plot binary features distribution by target variable with comprehensive error handling.
    Shows percentages of positive target class and handles missing values.
    """
    try:
        plt.rcParams["font.family"] = "Arial"
        plt.rcParams["font.size"] = fontsize
        plt.rcParams["axes.linewidth"] = 0.5

        title_fontsize = fontsize + 2
        subtitle_fontsize = fontsize
        annotation_fontsize = fontsize - 2

        primary_blue = "#1F4E79"
        secondary_red = "#D73027"
        light_gray = "#fafafa"

        n_vars = len(binary_vars)
        n_cols = min(5, n_vars)
        n_rows = (n_vars + n_cols - 1) // n_cols

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(5 * n_cols, n_rows * 5.5),
            constrained_layout=True,
        )
        fig.patch.set_facecolor(light_gray)

        if n_vars == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = axes if n_cols > 1 else [axes]
        else:
            axes = axes.flatten()

        for idx, var_name in enumerate(binary_vars):
            try:
                cross_tab = pd.crosstab(df[var_name].dropna(), df[target_col])
                cross_tab = cross_tab.reindex(columns=[0, 1], fill_value=0)

                labels = cross_tab.index
                total_by_cat = cross_tab.sum(axis=1)

                bars1 = axes[idx].bar(  # noqa: F841
                    labels,
                    cross_tab[0],
                    color=primary_blue,
                    alpha=0.8,
                    label="Negative Class",
                )
                bars2 = axes[idx].bar(  # noqa: F841
                    labels,
                    cross_tab[1],
                    bottom=cross_tab[0],
                    color=secondary_red,
                    alpha=0.8,
                    label="Positive Class",
                )

                axes[idx].set_title(
                    var_name,
                    fontsize=subtitle_fontsize,
                    fontweight="bold",
                    pad=25,
                )

                axes[idx].set_xticks(range(len(labels)))
                axes[idx].set_xticklabels(
                    labels,
                    rotation=0,
                    ha="center",
                    fontsize=subtitle_fontsize - 1,
                )

                axes[idx].spines["top"].set_visible(False)
                axes[idx].spines["right"].set_visible(False)
                axes[idx].spines["left"].set_visible(False)
                axes[idx].tick_params(left=False, labelleft=False)
                axes[idx].set_facecolor(light_gray)

                if idx == 0:
                    axes[idx].legend(
                        frameon=False,
                        loc="upper right",
                        fontsize=annotation_fontsize + 1,
                    )

                for i, label in enumerate(labels):
                    total_cat = total_by_cat[label]
                    if total_cat > 0:
                        positive_pct = (
                            cross_tab.loc[label, 1] / total_cat * 100
                        )
                        text_height = total_cat + (total_cat * 0.03)
                        axes[idx].text(
                            i,
                            text_height,
                            f"{positive_pct:.1f}%",
                            ha="center",
                            va="bottom",
                            fontsize=annotation_fontsize,
                            fontweight="bold",
                            color="black",
                        )

                missing_count = df[var_name].isna().sum()
                axes[idx].text(
                    0.02,
                    0.5,
                    f"Missing: {missing_count:,}",
                    transform=axes[idx].transAxes,
                    ha="left",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.3",
                        facecolor="white",
                        alpha=0.9,
                        edgecolor="gray",
                    ),
                    fontsize=annotation_fontsize,
                )

                y_max = axes[idx].get_ylim()[1]
                axes[idx].set_ylim(0, y_max * 1.1)

            except Exception as e:
                print(f"Error plotting feature {var_name}: {str(e)}")
                axes[idx].text(
                    0.5,
                    0.5,
                    f"Error plotting\\n{var_name}",
                    transform=axes[idx].transAxes,
                    ha="center",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.3", facecolor="red", alpha=0.3
                    ),
                )

        fig.suptitle(
            f"Binary Features Distribution by Target Variable\n(Percentages show positive class rate - {n_vars} features analyzed)",
            fontsize=title_fontsize,
            fontweight="bold",
        )

        return fig

    except Exception as e:
        print(f"Critical error in plot_binary_features_by_target: {str(e)}")
        return None


def plot_categorical_features_by_target(
    df, categorical_vars, target_col="TARGET", fontsize=14
):
    """
    Plot categorical features distribution by target variable with comprehensive error handling.
    Shows percentages of positive target class and handles missing values.
    """
    try:
        plt.rcParams["font.family"] = "Arial"
        plt.rcParams["font.size"] = fontsize
        plt.rcParams["axes.linewidth"] = 0.5

        title_fontsize = fontsize + 2
        subtitle_fontsize = fontsize
        annotation_fontsize = fontsize - 2

        primary_blue = "#1F4E79"
        secondary_red = "#D73027"
        light_gray = "#fafafa"

        n_vars = len(categorical_vars)
        n_cols = min(4, n_vars)
        n_rows = (n_vars + n_cols - 1) // n_cols

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(5.5 * n_cols, n_rows * 6),
            constrained_layout=True,
        )
        fig.patch.set_facecolor(light_gray)

        if n_vars == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = axes if n_cols > 1 else [axes]
        else:
            axes = axes.flatten()

        for idx, var_name in enumerate(categorical_vars):
            try:
                cross_tab = pd.crosstab(df[var_name].dropna(), df[target_col])
                cross_tab = cross_tab.reindex(columns=[0, 1], fill_value=0)

                labels = cross_tab.index
                total_by_cat = cross_tab.sum(axis=1)

                bars1 = axes[idx].bar(  # noqa: F841
                    labels,
                    cross_tab[0],
                    color=primary_blue,
                    alpha=0.8,
                    label="Negative Class",
                )
                bars2 = axes[idx].bar(  # noqa: F841
                    labels,
                    cross_tab[1],
                    bottom=cross_tab[0],
                    color=secondary_red,
                    alpha=0.8,
                    label="Positive Class",
                )

                axes[idx].set_title(
                    var_name,
                    fontsize=subtitle_fontsize,
                    fontweight="bold",
                    pad=25,
                )

                axes[idx].set_xticks(range(len(labels)))
                axes[idx].set_xticklabels(
                    labels,
                    rotation=45,
                    ha="right",
                    fontsize=annotation_fontsize + 1,
                )

                axes[idx].spines["top"].set_visible(False)
                axes[idx].spines["right"].set_visible(False)
                axes[idx].spines["left"].set_visible(False)
                axes[idx].spines["bottom"].set_visible(True)
                axes[idx].tick_params(left=False, labelleft=False)
                axes[idx].set_facecolor(light_gray)

                if idx == 0:
                    axes[idx].legend(
                        frameon=False,
                        loc="upper right",
                        fontsize=annotation_fontsize + 1,
                    )

                for i, label in enumerate(labels):
                    total_cat = total_by_cat[label]
                    if total_cat > 0:
                        positive_pct = (
                            cross_tab.loc[label, 1] / total_cat * 100
                        )
                        text_height = total_cat + (total_cat * 0.03)
                        axes[idx].text(
                            i,
                            text_height,
                            f"{positive_pct:.1f}%",
                            ha="center",
                            va="bottom",
                            fontsize=annotation_fontsize,
                            fontweight="bold",
                            color="black",
                        )

                missing_count = df[var_name].isna().sum()
                axes[idx].text(
                    0.02,
                    0.5,
                    f"Missing: {missing_count:,}",
                    transform=axes[idx].transAxes,
                    ha="left",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.3",
                        facecolor="white",
                        alpha=0.9,
                        edgecolor="gray",
                    ),
                    fontsize=annotation_fontsize,
                )

                y_max = axes[idx].get_ylim()[1]
                axes[idx].set_ylim(0, y_max * 1.1)

            except Exception as e:
                print(f"Error plotting feature {var_name}: {str(e)}")
                axes[idx].text(
                    0.5,
                    0.5,
                    f"Error plotting\\n{var_name}",
                    transform=axes[idx].transAxes,
                    ha="center",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.3", facecolor="red", alpha=0.3
                    ),
                )

        for idx in range(len(categorical_vars), len(axes)):
            axes[idx].axis("off")
            axes[idx].set_facecolor(light_gray)

        fig.suptitle(
            f"Categorical Features Distribution by Target Variable\n(Percentages show positive class rate - {n_vars} features analyzed)",
            fontsize=title_fontsize,
            fontweight="bold",
        )

        return fig

    except Exception as e:
        print(
            f"Critical error in plot_categorical_features_by_target: {str(e)}"
        )
        return None


def plot_discrete_features_by_target(
    df, discrete_vars, target_col="TARGET", fontsize=14
):
    """
    Plot discrete numerical features distribution by target variable with comprehensive error handling.
    Shows percentages of positive target class and handles missing values.
    """
    try:
        plt.rcParams["font.family"] = "Arial"
        plt.rcParams["font.size"] = fontsize
        plt.rcParams["axes.linewidth"] = 0.5

        title_fontsize = fontsize + 2
        subtitle_fontsize = fontsize
        annotation_fontsize = fontsize - 2

        primary_blue = "#1F4E79"
        secondary_red = "#D73027"
        light_gray = "#fafafa"

        n_vars = len(discrete_vars)
        n_cols = 4
        n_rows = (n_vars + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(22, n_rows * 6))
        fig.patch.set_facecolor(light_gray)
        fig.suptitle(
            f"Discrete Numerical Features Distribution by Target Variable\n(Percentages show positive class rate - {n_vars} features analyzed)",
            fontsize=title_fontsize,
            fontweight="bold",
            y=0.95,
        )

        if n_rows == 1:
            axes = [axes] if n_vars == 1 else axes
        else:
            axes = axes.flatten()

        for idx, var_name in enumerate(discrete_vars):
            try:
                feature_data = df[var_name].dropna()
                unique_values = sorted(feature_data.unique())

                if len(unique_values) > 15:
                    unique_values = unique_values[:15]
                    print(
                        f"Feature {var_name} truncated to first 15 values for visualization"
                    )

                cross_tab = pd.crosstab(df[var_name].dropna(), df[target_col])
                cross_tab = cross_tab.reindex(columns=[0, 1], fill_value=0)
                cross_tab = cross_tab.loc[unique_values]

                labels = [str(x) for x in cross_tab.index]
                total_by_cat = cross_tab.sum(axis=1)

                x_positions = range(len(labels))
                bars1 = axes[idx].bar(  # noqa: F841
                    x_positions,
                    cross_tab[0],
                    color=primary_blue,
                    alpha=0.8,
                    label="Negative Class",
                )
                bars2 = axes[idx].bar(  # noqa: F841
                    x_positions,
                    cross_tab[1],
                    bottom=cross_tab[0],
                    color=secondary_red,
                    alpha=0.8,
                    label="Positive Class",
                )

                axes[idx].set_title(
                    var_name,
                    fontsize=subtitle_fontsize,
                    fontweight="bold",
                    pad=25,
                )

                axes[idx].set_xticks(x_positions)
                axes[idx].set_xticklabels(
                    labels,
                    rotation=45,
                    ha="right",
                    fontsize=annotation_fontsize,
                )

                axes[idx].spines["top"].set_visible(False)
                axes[idx].spines["right"].set_visible(False)
                axes[idx].spines["left"].set_visible(False)
                axes[idx].tick_params(left=False, labelleft=False)
                axes[idx].set_facecolor(light_gray)

                if idx == 0:
                    axes[idx].legend(
                        frameon=False,
                        loc="upper right",
                        fontsize=annotation_fontsize + 1,
                    )

                for i, pos in enumerate(x_positions):
                    total_cat = total_by_cat.iloc[i]
                    if total_cat > 0:
                        positive_pct = cross_tab[1].iloc[i] / total_cat * 100
                        text_height = total_cat + (total_cat * 0.03)
                        axes[idx].text(
                            pos,
                            text_height,
                            f"{positive_pct:.1f}%",
                            ha="center",
                            va="bottom",
                            fontsize=annotation_fontsize,
                            fontweight="bold",
                            color="black",
                        )

                missing_count = df[var_name].isna().sum()
                axes[idx].text(
                    0.02,
                    0.5,
                    f"Missing: {missing_count:,}",
                    transform=axes[idx].transAxes,
                    ha="left",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.3",
                        facecolor="white",
                        alpha=0.9,
                        edgecolor="gray",
                    ),
                    fontsize=annotation_fontsize,
                )

                y_max = axes[idx].get_ylim()[1]
                axes[idx].set_ylim(0, y_max * 1.1)

            except Exception as e:
                print(f"Error plotting feature {var_name}: {str(e)}")
                axes[idx].text(
                    0.5,
                    0.5,
                    f"Error plotting\\\\n{var_name}",
                    transform=axes[idx].transAxes,
                    ha="center",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.3", facecolor="red", alpha=0.3
                    ),
                )

        for idx in range(len(discrete_vars), len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout(
            rect=[0, 0.03, 1, 0.95], pad=1.0, w_pad=1.0, h_pad=1.0
        )
        return fig

    except Exception as e:
        print(f"Critical error in plot_discrete_features_by_target: {str(e)}")
        return None


def plot_continuous_features_by_target(
    df, continuous_vars, target_col="TARGET", bins=30, fontsize=14
):
    """
    Plot continuous numerical features distribution by target variable with overlapping histograms.
    Shows density distributions with mean lines and statistics for each target class.
    """
    try:
        plt.rcParams["font.family"] = "Arial"
        plt.rcParams["font.size"] = fontsize
        plt.rcParams["axes.linewidth"] = 0.5

        title_fontsize = fontsize + 2
        subtitle_fontsize = fontsize
        annotation_fontsize = fontsize - 2

        primary_blue = "#1F4E79"
        secondary_red = "#D73027"
        light_gray = "#fafafa"

        n_vars = len(continuous_vars)
        n_cols = 3
        n_rows = (n_vars + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, n_rows * 5.5))
        fig.patch.set_facecolor(light_gray)
        fig.suptitle(
            f"Continuous Features Distribution by Target Variable\n(Density histograms with mean indicators - {n_vars} features analyzed)",
            fontsize=title_fontsize,
            fontweight="bold",
            y=0.95,
        )

        if n_rows == 1:
            axes = [axes] if n_vars == 1 else axes
        else:
            axes = axes.flatten()

        for idx, var_name in enumerate(continuous_vars):
            try:
                target_0 = df[df[target_col] == 0][var_name].dropna()
                target_1 = df[df[target_col] == 1][var_name].dropna()

                axes[idx].hist(
                    target_0,
                    bins=bins,
                    alpha=0.7,
                    color=primary_blue,
                    density=True,
                    label="Negative Class",
                    edgecolor="white",
                    linewidth=0.5,
                )
                axes[idx].hist(
                    target_1,
                    bins=bins,
                    alpha=0.7,
                    color=secondary_red,
                    density=True,
                    label="Positive Class",
                    edgecolor="white",
                    linewidth=0.5,
                )

                axes[idx].set_title(
                    var_name,
                    fontsize=subtitle_fontsize,
                    fontweight="bold",
                    pad=25,
                )

                axes[idx].spines["top"].set_visible(False)
                axes[idx].spines["right"].set_visible(False)
                axes[idx].spines["left"].set_visible(False)
                axes[idx].spines["bottom"].set_visible(True)
                axes[idx].set_yticks([])
                axes[idx].set_facecolor(light_gray)

                if idx == 0:
                    axes[idx].legend(
                        frameon=False,
                        loc="upper right",
                        fontsize=annotation_fontsize + 1,
                    )

                mean_0 = target_0.mean()
                mean_1 = target_1.mean()
                axes[idx].axvline(
                    mean_0,
                    color=primary_blue,
                    linestyle="--",
                    alpha=0.8,
                    linewidth=2,
                )
                axes[idx].axvline(
                    mean_1,
                    color=secondary_red,
                    linestyle="--",
                    alpha=0.8,
                    linewidth=2,
                )

                axes[idx].text(
                    0.02,
                    0.95,
                    f"Negative: μ={mean_0:.2f}",
                    transform=axes[idx].transAxes,
                    va="top",
                    fontsize=annotation_fontsize,
                    bbox=dict(
                        boxstyle="round,pad=0.3",
                        facecolor="white",
                        alpha=0.9,
                        edgecolor="gray",
                    ),
                )
                axes[idx].text(
                    0.02,
                    0.85,
                    f"Positive: μ={mean_1:.2f}",
                    transform=axes[idx].transAxes,
                    va="top",
                    fontsize=annotation_fontsize,
                    bbox=dict(
                        boxstyle="round,pad=0.3",
                        facecolor="white",
                        alpha=0.9,
                        edgecolor="gray",
                    ),
                )

                missing_count = df[var_name].isna().sum()
                axes[idx].text(
                    0.02,
                    0.5,
                    f"Missing: {missing_count:,}",
                    transform=axes[idx].transAxes,
                    ha="left",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.3",
                        facecolor="white",
                        alpha=0.9,
                        edgecolor="gray",
                    ),
                    fontsize=annotation_fontsize,
                )

            except Exception as e:
                print(f"Error plotting feature {var_name}: {str(e)}")
                axes[idx].text(
                    0.5,
                    0.5,
                    f"Error plotting\\\\n{var_name}",
                    transform=axes[idx].transAxes,
                    ha="center",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.3", facecolor="red", alpha=0.3
                    ),
                )

        for idx in range(len(continuous_vars), len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout(
            rect=[0, 0.03, 1, 0.95], pad=1.0, w_pad=1.0, h_pad=1.0
        )
        return fig

    except Exception as e:
        print(
            f"Critical error in plot_continuous_features_by_target: {str(e)}"
        )
        return None


def plot_high_card_categorical_interactive(
    df,
    categorical_vars,
    target_col="TARGET",
    fontsize=14,
    chart_height=400,
    title_padding=0.12,
):
    """
    Plot high cardinality categorical features using interactive Plotly pie charts.
    Shows all unique values with frequencies for detailed exploration.
    """
    try:
        colors = [
            "#1F4E79",
            "#2C5F8A",
            "#39709B",
            "#4681AC",
            "#5392BD",
            "#60A3CE",
            "#6DB4DF",
            "#7AC5F0",
            "#87D6FF",
            "#94E7FF",
            "#A1F8FF",
            "#E0E0E0",
        ]

        n_vars = len(categorical_vars)
        n_cols = 1 if n_vars == 1 else 2
        n_rows = (n_vars + n_cols - 1) // n_cols

        subplot_titles = []
        for var in categorical_vars:
            missing_count = df[var].isna().sum()
            unique_count = df[var].nunique()
            subplot_titles.append(
                f"{var}<br><sub>Missing: {missing_count:,} | Unique: {unique_count:,}</sub>"
            )

        fig = make_subplots(
            rows=n_rows,
            cols=n_cols,
            subplot_titles=subplot_titles,
            specs=[[{"type": "pie"}] * n_cols for _ in range(n_rows)],
            vertical_spacing=title_padding,
            horizontal_spacing=0.05,
        )

        for idx, var_name in enumerate(categorical_vars):
            try:
                row = (idx // n_cols) + 1
                col = (idx % n_cols) + 1

                value_counts = df[var_name].value_counts()
                labels = [str(x) for x in value_counts.index]
                sizes = value_counts.values

                pie_colors = colors * ((len(labels) // len(colors)) + 1)

                fig.add_trace(
                    go.Pie(
                        labels=labels,
                        values=sizes,
                        marker=dict(colors=pie_colors[: len(labels)]),
                        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>",
                        textinfo="percent",
                        textposition="inside",
                        showlegend=False,
                    ),
                    row=row,
                    col=col,
                )

            except Exception as e:
                print(f"Error plotting feature {var_name}: {str(e)}")

        fig.update_layout(
            title=dict(
                text=f"High Cardinality Categorical Features Distribution<br><sub>Interactive pie charts - {n_vars} features with all unique values</sub>",
                x=0.5,
                y=0.95,
                font=dict(size=fontsize + 2),
            ),
            height=n_rows * chart_height,
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(family="Arial", size=fontsize - 1),
            margin=dict(t=100),
        )

        return fig

    except Exception as e:
        print(
            f"Critical error in plot_high_card_categorical_interactive: {str(e)}"
        )
        return None


def plot_temporal_features_by_target_bureau(
    df, temporal_vars, target_col="TARGET", bins=30, fontsize=14
):
    """
    Plot temporal features distribution by target variable with overlapping histograms.
    Shows density distributions with mean lines for temporal patterns analysis.
    """
    try:
        plt.rcParams["font.family"] = "Arial"
        plt.rcParams["font.size"] = fontsize
        plt.rcParams["axes.linewidth"] = 0.5

        title_fontsize = fontsize + 2
        subtitle_fontsize = fontsize
        annotation_fontsize = fontsize - 2

        primary_blue = "#1F4E79"
        secondary_red = "#D73027"
        light_gray = "#fafafa"

        n_vars = len(temporal_vars)
        n_cols = 3
        n_rows = (n_vars + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, n_rows * 5.5))
        fig.patch.set_facecolor(light_gray)
        fig.suptitle(
            f"Temporal Features Distribution by Target Variable\n(Density histograms showing time-based patterns - {n_vars} features analyzed)",
            fontsize=title_fontsize,
            fontweight="bold",
            y=0.95,
        )

        if n_rows == 1:
            axes = [axes] if n_vars == 1 else axes
        else:
            axes = axes.flatten()

        for idx, var_name in enumerate(temporal_vars):
            try:
                target_0 = df[df[target_col] == 0][var_name].dropna()
                target_1 = df[df[target_col] == 1][var_name].dropna()

                combined_data = pd.concat([target_0, target_1])
                data_range = combined_data.max() - combined_data.min()
                unique_values = combined_data.nunique()

                if "MONTHS_BALANCE" in var_name:
                    adaptive_bins = min(unique_values, 50)
                    range_limits = None
                elif unique_values < 100 or data_range == 0:
                    adaptive_bins = min(unique_values, 30)
                    range_limits = None
                elif "ENDDATE" in var_name or "UPDATE" in var_name:
                    q1, q99 = combined_data.quantile([0.01, 0.99])
                    filtered_data = combined_data[
                        (combined_data >= q1) & (combined_data <= q99)
                    ]
                    adaptive_bins = min(
                        50, max(20, int(filtered_data.nunique() / 10))
                    )
                    range_limits = (q1, q99)
                else:
                    adaptive_bins = bins
                    range_limits = None

                if range_limits:
                    axes[idx].hist(
                        target_0,
                        bins=adaptive_bins,
                        alpha=0.7,
                        color=primary_blue,
                        density=True,
                        label="Negative Class",
                        edgecolor="white",
                        linewidth=0.5,
                        range=range_limits,
                    )
                    axes[idx].hist(
                        target_1,
                        bins=adaptive_bins,
                        alpha=0.7,
                        color=secondary_red,
                        density=True,
                        label="Positive Class",
                        edgecolor="white",
                        linewidth=0.5,
                        range=range_limits,
                    )
                else:
                    axes[idx].hist(
                        target_0,
                        bins=adaptive_bins,
                        alpha=0.7,
                        color=primary_blue,
                        density=True,
                        label="Negative Class",
                        edgecolor="white",
                        linewidth=0.5,
                    )
                    axes[idx].hist(
                        target_1,
                        bins=adaptive_bins,
                        alpha=0.7,
                        color=secondary_red,
                        density=True,
                        label="Positive Class",
                        edgecolor="white",
                        linewidth=0.5,
                    )

                axes[idx].set_title(
                    var_name,
                    fontsize=subtitle_fontsize,
                    fontweight="bold",
                    pad=25,
                )

                axes[idx].spines["top"].set_visible(False)
                axes[idx].spines["right"].set_visible(False)
                axes[idx].spines["left"].set_visible(False)
                axes[idx].spines["bottom"].set_visible(True)
                axes[idx].set_yticks([])
                axes[idx].set_facecolor(light_gray)

                if idx == 0:
                    axes[idx].legend(
                        frameon=False,
                        loc="upper right",
                        fontsize=annotation_fontsize + 1,
                    )

                mean_0 = target_0.mean()
                mean_1 = target_1.mean()
                axes[idx].axvline(
                    mean_0,
                    color=primary_blue,
                    linestyle="--",
                    alpha=0.8,
                    linewidth=2,
                )
                axes[idx].axvline(
                    mean_1,
                    color=secondary_red,
                    linestyle="--",
                    alpha=0.8,
                    linewidth=2,
                )

                if "DAYS_" in var_name:
                    days_0_years = abs(mean_0) / 365
                    days_1_years = abs(mean_1) / 365
                    axes[idx].text(
                        0.02,
                        0.95,
                        f"Negative: {days_0_years:.1f}y ago",
                        transform=axes[idx].transAxes,
                        va="top",
                        fontsize=annotation_fontsize,
                        bbox=dict(
                            boxstyle="round,pad=0.3",
                            facecolor="white",
                            alpha=0.9,
                            edgecolor="gray",
                        ),
                    )
                    axes[idx].text(
                        0.02,
                        0.85,
                        f"Positive: {days_1_years:.1f}y ago",
                        transform=axes[idx].transAxes,
                        va="top",
                        fontsize=annotation_fontsize,
                        bbox=dict(
                            boxstyle="round,pad=0.3",
                            facecolor="white",
                            alpha=0.9,
                            edgecolor="gray",
                        ),
                    )
                elif "MONTHS_" in var_name:
                    axes[idx].text(
                        0.02,
                        0.95,
                        f"Negative: {mean_0:.1f}m",
                        transform=axes[idx].transAxes,
                        va="top",
                        fontsize=annotation_fontsize,
                        bbox=dict(
                            boxstyle="round,pad=0.3",
                            facecolor="white",
                            alpha=0.9,
                            edgecolor="gray",
                        ),
                    )
                    axes[idx].text(
                        0.02,
                        0.85,
                        f"Positive: {mean_1:.1f}m",
                        transform=axes[idx].transAxes,
                        va="top",
                        fontsize=annotation_fontsize,
                        bbox=dict(
                            boxstyle="round,pad=0.3",
                            facecolor="white",
                            alpha=0.9,
                            edgecolor="gray",
                        ),
                    )
                else:
                    axes[idx].text(
                        0.02,
                        0.95,
                        f"Negative: μ={mean_0:.2f}",
                        transform=axes[idx].transAxes,
                        va="top",
                        fontsize=annotation_fontsize,
                        bbox=dict(
                            boxstyle="round,pad=0.3",
                            facecolor="white",
                            alpha=0.9,
                            edgecolor="gray",
                        ),
                    )
                    axes[idx].text(
                        0.02,
                        0.85,
                        f"Positive: μ={mean_1:.2f}",
                        transform=axes[idx].transAxes,
                        va="top",
                        fontsize=annotation_fontsize,
                        bbox=dict(
                            boxstyle="round,pad=0.3",
                            facecolor="white",
                            alpha=0.9,
                            edgecolor="gray",
                        ),
                    )

                missing_count = df[var_name].isna().sum()
                axes[idx].text(
                    0.02,
                    0.5,
                    f"Missing: {missing_count:,}",
                    transform=axes[idx].transAxes,
                    ha="left",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.3",
                        facecolor="white",
                        alpha=0.9,
                        edgecolor="gray",
                    ),
                    fontsize=annotation_fontsize,
                )

            except Exception as e:
                print(f"Error plotting feature {var_name}: {str(e)}")
                axes[idx].text(
                    0.5,
                    0.5,
                    f"Error plotting\n{var_name}",
                    transform=axes[idx].transAxes,
                    ha="center",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.3", facecolor="red", alpha=0.3
                    ),
                )

        for idx in range(len(temporal_vars), len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout(
            rect=[0, 0.03, 1, 0.95], pad=1.0, w_pad=1.0, h_pad=1.0
        )
        return fig

    except Exception as e:
        print(f"Critical error in plot_temporal_features_by_target: {str(e)}")
        return None


def plot_amount_features_by_target(
    df, amount_vars, target_col="TARGET", fontsize=14
):
    """
    Plot amount features using box plots and violin plots with log scaling.
    Handles extreme outliers and wide value ranges typical in financial data.
    """
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["font.size"] = fontsize
    plt.rcParams["axes.linewidth"] = 0.5

    title_fontsize = fontsize + 2
    subtitle_fontsize = fontsize
    annotation_fontsize = fontsize - 2

    primary_blue = "#1F4E79"
    secondary_red = "#D73027"
    light_gray = "#fafafa"

    n_vars = len(amount_vars)
    n_cols = 2
    n_rows = (n_vars + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 6))
    fig.patch.set_facecolor(light_gray)
    fig.suptitle(
        f"Amount Features Distribution by Target Variable\n(Box plots with log scaling - {n_vars} financial features analyzed)",
        fontsize=title_fontsize,
        fontweight="bold",
        y=0.96,
    )

    if n_rows == 1:
        axes = [axes] if n_vars == 1 else axes
    else:
        axes = axes.flatten()

    for idx, var_name in enumerate(amount_vars):
        try:
            non_zero_data = df[df[var_name] > 0][var_name]

            if len(non_zero_data) == 0:
                axes[idx].text(
                    0.5,
                    0.5,
                    f"No positive values\nin {var_name}",
                    transform=axes[idx].transAxes,
                    ha="center",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.5", facecolor="orange", alpha=0.3
                    ),
                )
                continue

            data_for_plot = []
            labels = []
            colors = []

            target_0_amounts = df[(df[target_col] == 0) & (df[var_name] > 0)][
                var_name
            ]
            target_1_amounts = df[(df[target_col] == 1) & (df[var_name] > 0)][
                var_name
            ]

            if len(target_0_amounts) > 0:
                data_for_plot.append(target_0_amounts)
                labels.append("Negative Class")
                colors.append(primary_blue)

            if len(target_1_amounts) > 0:
                data_for_plot.append(target_1_amounts)
                labels.append("Positive Class")
                colors.append(secondary_red)

            if len(data_for_plot) == 0:
                continue

            bp = axes[idx].boxplot(
                data_for_plot,
                labels=labels,
                patch_artist=True,
                showfliers=False,
                widths=0.6,
            )

            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
                patch.set_edgecolor("black")
                patch.set_linewidth(1)

            for element in ["whiskers", "fliers", "medians", "caps"]:
                plt.setp(bp[element], color="black", linewidth=1.2)

            axes[idx].set_yscale("log")
            axes[idx].set_title(
                var_name.replace("AMT_", ""),
                fontsize=subtitle_fontsize,
                fontweight="bold",
                pad=20,
            )

            axes[idx].spines["top"].set_visible(False)
            axes[idx].spines["right"].set_visible(False)
            axes[idx].set_facecolor(light_gray)
            axes[idx].grid(True, alpha=0.3, linestyle="-", linewidth=0.5)

            total_records = len(df)
            zero_count = (df[var_name] == 0).sum()
            missing_count = df[var_name].isna().sum()
            positive_count = (df[var_name] > 0).sum()

            stats_text = f"Zero values: {zero_count:,} ({zero_count / total_records * 100:.1f}%)\n"
            stats_text += f"Missing: {missing_count:,} ({missing_count / total_records * 100:.1f}%)\n"
            stats_text += f"Positive: {positive_count:,} ({positive_count / total_records * 100:.1f}%)"

            axes[idx].text(
                0.02,
                0.98,
                stats_text,
                transform=axes[idx].transAxes,
                va="top",
                fontsize=annotation_fontsize,
                bbox=dict(
                    boxstyle="round,pad=0.4",
                    facecolor="white",
                    alpha=0.9,
                    edgecolor="gray",
                ),
            )

            if len(target_0_amounts) > 0 and len(target_1_amounts) > 0:
                median_0 = target_0_amounts.median()
                median_1 = target_1_amounts.median()
                mean_0 = target_0_amounts.mean()
                mean_1 = target_1_amounts.mean()

                comparison_text = f"Median Ratio: {median_1 / median_0:.2f}x\n"
                comparison_text += f"Mean Ratio: {mean_1 / mean_0:.2f}x"

                axes[idx].text(
                    0.98,
                    0.98,
                    comparison_text,
                    transform=axes[idx].transAxes,
                    ha="right",
                    va="top",
                    fontsize=annotation_fontsize,
                    bbox=dict(
                        boxstyle="round,pad=0.4",
                        facecolor="lightyellow",
                        alpha=0.9,
                        edgecolor="orange",
                    ),
                )

            y_min, y_max = axes[idx].get_ylim()
            if y_max / y_min > 1e6:
                axes[idx].set_ylabel(
                    "Amount (Log Scale)", fontsize=annotation_fontsize + 1
                )

        except Exception as e:
            print(f"Error plotting amount feature {var_name}: {str(e)}")
            axes[idx].text(
                0.5,
                0.5,
                f"Error plotting\n{var_name}",
                transform=axes[idx].transAxes,
                ha="center",
                va="center",
                bbox=dict(
                    boxstyle="round,pad=0.3", facecolor="red", alpha=0.3
                ),
            )

    for idx in range(len(amount_vars), len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout(rect=[0, 0.03, 1, 0.94], pad=1.5, w_pad=2.0, h_pad=2.0)
    return fig


def analyze_missingness_heatmap_correlation(
    train_df, test_df, feature_domains, priority_categories
):
    """Generate missingness heatmap and correlation analysis for strategic insights."""

    print("Creating Missingness Heatmap & Correlation Analysis...")
    print("=" * 65)

    start_time = time.time()
    start_memory = psutil.virtual_memory().percent

    high_missing_features = []
    for tier_data in priority_categories.values():
        for feature_info in tier_data:
            if feature_info["missing_pct"] > 30:
                high_missing_features.append(feature_info["feature"])

    high_missing_features = high_missing_features[:50]

    if len(high_missing_features) < 10:
        print(
            "Insufficient high-missing features for meaningful heatmap visualization"
        )
        return None, None, None

    train_missing_matrix = train_df[high_missing_features].isnull().astype(int)

    missing_correlations = train_missing_matrix.corr()

    highly_correlated_pairs = []
    for i in range(len(missing_correlations.columns)):
        for j in range(i + 1, len(missing_correlations.columns)):
            corr_value = missing_correlations.iloc[i, j]
            if abs(corr_value) > 0.7:
                highly_correlated_pairs.append(
                    {
                        "feature_1": missing_correlations.columns[i],
                        "feature_2": missing_correlations.columns[j],
                        "correlation": corr_value,
                    }
                )

    highly_correlated_pairs.sort(
        key=lambda x: abs(x["correlation"]), reverse=True
    )

    domain_missing_patterns = {}
    for domain, features in feature_domains.items():
        if not features:
            continue

        domain_features = [f for f in features if f in train_df.columns]
        if not domain_features:
            continue

        domain_missing_rates = []
        for feature in domain_features:
            missing_rate = train_df[feature].isnull().sum() / len(train_df)
            domain_missing_rates.append(missing_rate)

        domain_missing_patterns[domain] = {
            "mean_missing_rate": np.mean(domain_missing_rates),
            "std_missing_rate": np.std(domain_missing_rates),
            "max_missing_rate": np.max(domain_missing_rates),
            "features_over_50pct": sum(
                1 for rate in domain_missing_rates if rate > 0.5
            ),
        }

    plt.style.use("default")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    fig.patch.set_facecolor("#fafafa")

    sns.heatmap(
        missing_correlations,
        cmap="RdBu_r",
        center=0,
        square=True,
        cbar_kws={"shrink": 0.6, "pad": 0.02},
        ax=ax1,
        linewidths=0,
        rasterized=True,
    )
    ax1.set_title(
        "Missing Value Correlation Matrix",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )
    ax1.set_xlabel("")
    ax1.set_ylabel("")
    ax1.tick_params(axis="both", labelsize=8, length=0)
    for spine in ax1.spines.values():
        spine.set_visible(False)

    domain_names = [
        d.replace("_", " ").title() for d in domain_missing_patterns.keys()
    ]
    mean_rates = [
        domain_missing_patterns[d]["mean_missing_rate"] * 100
        for d in domain_missing_patterns.keys()
    ]
    colors = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
    ][: len(domain_names)]

    bars = ax2.bar(
        range(len(domain_names)),
        mean_rates,
        color=colors,
        alpha=0.8,
        width=0.6,
    )
    ax2.set_title(
        "Average Missing Rate by Domain",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )
    ax2.set_xticks(range(len(domain_names)))
    ax2.set_xticklabels(domain_names, rotation=45, ha="right", fontsize=11)
    ax2.set_yticks([])
    ax2.grid(False)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.set_facecolor("#fafafa")

    for i, (bar, rate) in enumerate(zip(bars, mean_rates)):
        ax2.text(
            i,
            rate + max(mean_rates) * 0.02,
            f"{rate:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax2.set_ylim(0, max(mean_rates) * 1.15)

    plt.suptitle(
        "Missingness Pattern Analysis", fontsize=16, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    plt.tight_layout()
    plt.show()

    current_memory = psutil.virtual_memory().percent
    analysis_time = time.time() - start_time

    print("MISSINGNESS CORRELATION INSIGHTS:")
    print(f"High correlation pairs found: {len(highly_correlated_pairs)}")
    if highly_correlated_pairs:
        print(
            f"Strongest correlation: {highly_correlated_pairs[0]['correlation']:.3f}"
        )
        print(
            f"  Between: {highly_correlated_pairs[0]['feature_1'][:30]} & {highly_correlated_pairs[0]['feature_2'][:30]}"
        )

    print(
        f"Domain with highest missing rate: {max(domain_missing_patterns.items(), key=lambda x: x[1]['mean_missing_rate'])[0].upper()}"
    )
    print(f"Total features analyzed: {len(high_missing_features)}")

    print("=" * 65)
    print(
        f"Memory Usage: {start_memory:.1f}% -> {current_memory:.1f}% | Analysis Time: {analysis_time:.2f}s"
    )
    print("Missingness Heatmap Analysis: COMPLETED")

    return (
        missing_correlations,
        highly_correlated_pairs,
        domain_missing_patterns,
    )


def create_umap_3d_target_visualization(X_train_manifold, y_train):
    """
    UMAP 3D visualization with optimal data-ink ratio.
    Args:
        X_train_manifold (pd.DataFrame): Training manifold features
        y_train (pd.Series): Training target labels
    Returns:
        plotly.graph_objects.Figure: 3D UMAP visualization figure
    """

    print("Creating UMAP 3D Target Visualization...")
    print("=" * 50)

    sample_size = min(50000, len(X_train_manifold))
    sample_idx = np.random.choice(
        len(X_train_manifold), sample_size, replace=False
    )

    umap_sample = X_train_manifold.iloc[sample_idx, [0, 1, 2]].values
    target_sample = y_train.iloc[sample_idx].values

    default_mask = target_sample == 1
    good_mask = target_sample == 0

    fig = go.Figure()

    fig.add_trace(
        go.Scatter3d(
            x=umap_sample[good_mask, 0],
            y=umap_sample[good_mask, 1],
            z=umap_sample[good_mask, 2],
            mode="markers",
            marker=dict(
                size=2, color="#2E86AB", opacity=0.6, line=dict(width=0)
            ),
            name="Good Credit",
            hovertemplate="<b>Good Credit</b><br>UMAP1: %{x:.2f}<br>UMAP2: %{y:.2f}<br>UMAP3: %{z:.2f}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=umap_sample[default_mask, 0],
            y=umap_sample[default_mask, 1],
            z=umap_sample[default_mask, 2],
            mode="markers",
            marker=dict(
                size=3, color="#A23B72", opacity=0.8, line=dict(width=0)
            ),
            name="Default Risk",
            hovertemplate="<b>Default Risk</b><br>UMAP1: %{x:.2f}<br>UMAP2: %{y:.2f}<br>UMAP3: %{z:.2f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text="UMAP Manifold: Credit Default Risk Patterns",
            font=dict(size=16, color="#2C3E50"),
            x=0.5,
        ),
        scene=dict(
            xaxis=dict(
                title="UMAP Dimension 1", showgrid=False, zeroline=False
            ),
            yaxis=dict(
                title="UMAP Dimension 2", showgrid=False, zeroline=False
            ),
            zaxis=dict(
                title="UMAP Dimension 3", showgrid=False, zeroline=False
            ),
            bgcolor="white",
            camera=dict(eye=dict(x=1.2, y=1.2, z=1.2)),
        ),
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="#E5E5E5",
            borderwidth=1,
        ),
        margin=dict(l=0, r=0, b=0, t=40),
        width=900,
        height=700,
        paper_bgcolor="white",
        plot_bgcolor="white",
    )

    default_rate = target_sample.mean() * 100
    sample_text = (
        f"Sample: {sample_size:,} clients | Default Rate: {default_rate:.1f}%"
    )

    fig.add_annotation(
        text=sample_text,
        xref="paper",
        yref="paper",
        x=0.02,
        y=0.02,
        showarrow=False,
        font=dict(size=10, color="#7F8C8D"),
        bgcolor="rgba(255,255,255,0.8)",
        bordercolor="#E5E5E5",
        borderwidth=1,
    )

    print(f"Visualization created: {sample_size:,} samples")
    print(f"Default cases: {default_mask.sum():,} ({default_rate:.1f}%)")

    return fig


def create_clustering_target_heatmap(X_train_clustering, y_train):
    """
    Clustering analysis with target distribution insights.
    Args:
        X_train_clustering (pd.DataFrame): Training clustering features
        y_train (pd.Series): Training target labels
    Returns:
        tuple: matplotlib figure and combined statistics DataFrame
    """

    cluster_cols = ["kmeans_cluster", "mb_kmeans_cluster", "birch_cluster"]

    cluster_stats = []
    for col in cluster_cols:
        cluster_target = pd.crosstab(
            X_train_clustering[col], y_train, normalize="index"
        )
        cluster_counts = X_train_clustering[col].value_counts().sort_index()

        stats_df = pd.DataFrame(
            {
                "Default_Rate": cluster_target[1] * 100,
                "Count": cluster_counts,
                "Percentage": (cluster_counts / len(X_train_clustering)) * 100,
            }
        )
        stats_df["Algorithm"] = (
            col.replace("_cluster", "").replace("mb_", "MiniBatch_").title()
        )
        stats_df["Cluster"] = stats_df.index
        cluster_stats.append(stats_df)

    combined_stats = pd.concat(cluster_stats, ignore_index=True)

    pivot_default = combined_stats.pivot(
        index="Algorithm", columns="Cluster", values="Default_Rate"
    )
    pivot_count = combined_stats.pivot(
        index="Algorithm", columns="Cluster", values="Percentage"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    sns.heatmap(
        pivot_default,
        annot=True,
        fmt=".1f",
        cmap="RdBu_r",
        center=8.0,
        cbar_kws={"label": "Default Rate (%)", "shrink": 0.8},
        ax=ax1,
        linewidths=1,
        linecolor="white",
        annot_kws={"size": 11, "weight": "bold"},
    )

    ax1.set_title(
        "Default Rate Distribution by Cluster",
        fontsize=15,
        fontweight="bold",
        pad=25,
        color="#2C3E50",
    )
    ax1.set_xlabel(
        "Cluster ID", fontsize=13, fontweight="medium", color="#34495E"
    )
    ax1.set_ylabel(
        "Clustering Algorithm",
        fontsize=13,
        fontweight="medium",
        color="#34495E",
    )
    ax1.tick_params(colors="#2C3E50", labelsize=11)

    sns.heatmap(
        pivot_count,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        cbar_kws={"label": "Population (%)", "shrink": 0.8},
        ax=ax2,
        linewidths=1,
        linecolor="white",
        annot_kws={"size": 11, "weight": "bold"},
    )

    ax2.set_title(
        "Cluster Population Distribution",
        fontsize=15,
        fontweight="bold",
        pad=25,
        color="#2C3E50",
    )
    ax2.set_xlabel(
        "Cluster ID", fontsize=13, fontweight="medium", color="#34495E"
    )
    ax2.set_ylabel("")
    ax2.tick_params(colors="#2C3E50", labelsize=11)

    plt.subplots_adjust(wspace=0.4)

    for ax in [ax1, ax2]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("#E5E5E5")
        ax.spines["left"].set_color("#E5E5E5")

    return fig, combined_stats


def visualize_isolation_forest_comprehensive(X_train_isolation, y_train):
    """
    Professional Isolation Forest comprehensive analysis with feature insights.
    Args:
        X_train_isolation (pd.DataFrame): Training isolation forest features
        y_train (pd.Series): Training target labels
    Returns:
        dict: Feature importance and outlier statistics
    """
    iso_features = X_train_isolation.copy()
    target = y_train

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 9))
    fig.patch.set_facecolor("#FAFAFA")
    fig.suptitle(
        "Isolation Forest Analysis:\nOutlier Detection & Default Risk",
        fontsize=18,
        fontweight="700",
        y=0.95,
        color="#2C3E50",
    )

    normal_scores = iso_features[iso_features["is_outlier"] == 0]["iso_score"]
    outlier_scores = iso_features[iso_features["is_outlier"] == 1]["iso_score"]

    ax1.hist(
        normal_scores,
        bins=50,
        alpha=0.7,
        color="#2E86AB",
        label=f"Normal ({len(normal_scores):,})",
        density=True,
    )
    ax1.hist(
        outlier_scores,
        bins=30,
        alpha=0.8,
        color="#A23B72",
        label=f"Outliers ({len(outlier_scores):,})",
        density=True,
    )

    ax1.axvline(
        normal_scores.mean(), color="#2E86AB", linestyle="--", alpha=0.8
    )
    ax1.axvline(
        outlier_scores.mean(), color="#A23B72", linestyle="--", alpha=0.8
    )

    ax1.set_xlabel("Isolation Score", fontsize=12, fontweight="500")
    ax1.set_ylabel("Density", fontsize=12, fontweight="500")
    ax1.set_title(
        "Isolation Score Distribution", fontsize=14, fontweight="600", pad=20
    )
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3, linestyle="-", linewidth=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    outlier_default_pct = (
        pd.crosstab(iso_features["is_outlier"], target, normalize="index")
        * 100
    )

    outlier_labels_map = {0: "Normal", 1: "Outlier"}
    outlier_default_pct.index = [
        outlier_labels_map[i] for i in outlier_default_pct.index
    ]

    colors = ["#2E86AB", "#A23B72"]
    outlier_default_pct.plot(
        kind="bar",
        ax=ax2,
        color=colors,
        alpha=0.8,
        edgecolor="white",
        linewidth=1,
    )

    ax2.set_xlabel("Client Type", fontsize=12, fontweight="500")
    ax2.set_ylabel("Default Rate (%)", fontsize=12, fontweight="500")
    ax2.set_title(
        "Default Rate by Outlier Status", fontsize=14, fontweight="600", pad=20
    )
    ax2.legend(["Good Client", "Default"], fontsize=11)
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=0)

    for i, (idx, row) in enumerate(outlier_default_pct.iterrows()):
        for j, val in enumerate(row):
            ax2.text(
                i,
                val + 1,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="600",
            )

    ax2.grid(axis="y", alpha=0.3, linestyle="-", linewidth=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    default_samples = iso_features[target == 1]["iso_score"]
    normal_samples = iso_features[target == 0]["iso_score"]

    ax3.scatter(
        normal_samples,
        np.random.normal(0, 0.05, len(normal_samples)),
        alpha=0.6,
        s=8,
        color="#2E86AB",
        label=f"Good Clients ({len(normal_samples):,})",
    )
    ax3.scatter(
        default_samples,
        np.random.normal(1, 0.05, len(default_samples)),
        alpha=0.8,
        s=12,
        color="#A23B72",
        label=f"Defaults ({len(default_samples):,})",
    )

    ax3.set_xlabel("Isolation Score", fontsize=12, fontweight="500")
    ax3.set_ylabel("Target (Jittered)", fontsize=12, fontweight="500")
    ax3.set_title(
        "Isolation Score vs Default Status",
        fontsize=14,
        fontweight="600",
        pad=20,
    )
    ax3.legend(fontsize=11)
    ax3.set_yticks([0, 1])
    ax3.set_yticklabels(["Good Client", "Default"])
    ax3.grid(alpha=0.3, linestyle="-", linewidth=0.5)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    normal_default_rate = target[iso_features["is_outlier"] == 0].mean() * 100
    outlier_default_rate = target[iso_features["is_outlier"] == 1].mean() * 100
    outlier_count = iso_features["is_outlier"].sum()
    normal_count = len(iso_features) - outlier_count

    feature_importance = abs(iso_features.corrwith(target)).sort_values(
        ascending=False
    )
    top_features = feature_importance.head(4)

    stats_text = f"""Isolation Forest Summary:
Normal Clients: {normal_count:,} ({(normal_count / len(iso_features)) * 100:.1f}%)
Outliers Detected: {outlier_count:,} ({(outlier_count / len(iso_features)) * 100:.1f}%)

Default Rates:
- Normal: {normal_default_rate:.2f}%
- Outliers: {outlier_default_rate:.2f}%
- Lift: {outlier_default_rate / normal_default_rate:.2f}x

Feature Correlations (Top 4):
- {top_features.index[0]}: {top_features.iloc[0]:.3f}
- {top_features.index[1]}: {top_features.iloc[1]:.3f}
- {top_features.index[2]}: {top_features.iloc[2]:.3f}
- {top_features.index[3]}: {top_features.iloc[3]:.3f}

Score Statistics:
- Normal Mean: {normal_scores.mean():.4f}
- Outlier Mean: {outlier_scores.mean():.4f}
- Separation: {abs(normal_scores.mean() - outlier_scores.mean()):.4f}"""

    ax4.text(
        0.05,
        0.95,
        stats_text,
        transform=ax4.transAxes,
        fontsize=11,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="white",
            alpha=0.9,
            edgecolor="#CCCCCC",
        ),
    )
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.axis("off")

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.3, wspace=0.3, top=0.92)

    plt.show()

    return {
        "feature_importance": feature_importance,
        "outlier_stats": {
            "normal_count": normal_count,
            "outlier_count": outlier_count,
            "normal_default_rate": normal_default_rate,
            "outlier_default_rate": outlier_default_rate,
            "lift": outlier_default_rate / normal_default_rate,
        },
    }


def visualize_pca_explained_variance(
    explained_variance_ratio, cumulative_variance
):
    """Professional PCA explained variance visualization with optimal data-ink ratio.
    Args:
        explained_variance_ratio (array-like): Individual component variance ratios
        cumulative_variance (array-like): Cumulative variance explained
    """
    n_components = len(explained_variance_ratio)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "PCA Dimensionality Analysis", fontsize=16, fontweight="700", y=0.98
    )

    bars = ax1.bar(
        range(1, n_components + 1),
        explained_variance_ratio,
        color="#34495E",
        alpha=0.85,
        edgecolor="none",
    )

    max_var_idx = np.argmax(explained_variance_ratio)
    bars[max_var_idx].set_color("#2E86AB")

    ax1.set_xlabel("Principal Component", fontsize=11, color="#2C3E50")
    ax1.set_ylabel("Variance Explained", fontsize=11, color="#2C3E50")
    ax1.set_title(
        "Individual Components",
        fontsize=13,
        fontweight="600",
        pad=15,
        color="#2C3E50",
    )

    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#BDC3C7")
    ax1.spines["bottom"].set_color("#BDC3C7")
    ax1.tick_params(colors="#7F8C8D", labelsize=9)

    ax2.plot(
        range(1, n_components + 1),
        cumulative_variance,
        color="#2E86AB",
        linewidth=2.5,
        marker="o",
        markersize=5,
        markerfacecolor="#E8F4FD",
        markeredgecolor="#2E86AB",
        markeredgewidth=1.5,
    )

    var_95_idx = np.where(cumulative_variance >= 0.95)[0]
    var_99_idx = np.where(cumulative_variance >= 0.99)[0]

    if len(var_95_idx) > 0:
        ax2.axhline(
            y=0.95, color="#95A5A6", linestyle="--", alpha=0.6, linewidth=1.5
        )
        ax2.text(
            n_components * 0.7,
            0.95,
            "95% threshold",
            ha="center",
            va="bottom",
            fontsize=10,
            color="#7F8C8D",
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="white",
                alpha=0.8,
                edgecolor="none",
            ),
        )

    if len(var_99_idx) > 0:
        ax2.axhline(
            y=0.99, color="#95A5A6", linestyle="--", alpha=0.6, linewidth=1.5
        )
        ax2.text(
            n_components * 0.3,
            0.99,
            "99% threshold",
            ha="center",
            va="bottom",
            fontsize=10,
            color="#7F8C8D",
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="white",
                alpha=0.8,
                edgecolor="none",
            ),
        )

    ax2.set_xlabel("Principal Component", fontsize=11, color="#2C3E50")
    ax2.set_ylabel("Cumulative Variance", fontsize=11, color="#2C3E50")
    ax2.set_title(
        "Cumulative Explanation",
        fontsize=13,
        fontweight="600",
        pad=15,
        color="#2C3E50",
    )
    ax2.set_ylim(0.5, 1.02)

    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#BDC3C7")
    ax2.spines["bottom"].set_color("#BDC3C7")
    ax2.tick_params(colors="#7F8C8D", labelsize=9)

    final_var = cumulative_variance[-1]
    ax2.text(
        n_components * 0.85,
        final_var - 0.02,
        f"{final_var:.3f}",
        fontsize=12,
        fontweight="700",
        color="#2E86AB",
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="#E8F4FD",
            alpha=0.9,
            edgecolor="none",
        ),
    )

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.25, top=0.92)
    plt.show()

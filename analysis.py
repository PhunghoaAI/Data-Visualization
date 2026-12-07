"""Reusable calculations and plots for the Student Performance notebook."""

from math import ceil
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import binomtest
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Exam_Score"
SEED = 42
MIS_COVERAGE = 0.10
ALPHAS = [0.01, 0.1, 1, 10, 100]
SCALE_FLOOR = 0.1
METHODS = {"Fixed": "#00587E", "Adaptive": "#7548DB"}
GROUPS = {
    "Study hours": ["<15", "15–24", "≥25"],
    "Attendance": ["<70%", "70–84%", "≥85%"],
    "Resources": ["Low", "Medium", "High"],
}
COLORS = {"ink": "#003054", "blue": "#007D9C", "violet": "#7548DB", "tail": "#B94D23"}
DISPLAY_NAMES = {
    "Hours_Studied": "Study hours",
    "Attendance": "Attendance",
    "Sleep_Hours": "Sleep hours",
    "Previous_Scores": "Previous score",
    "Tutoring_Sessions": "Tutoring",
    "Physical_Activity": "Physical activity",
    TARGET: "Exam score",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.labelcolor": COLORS["ink"], "axes.titlecolor": COLORS["ink"],
    "xtick.color": COLORS["ink"], "ytick.color": COLORS["ink"],
    "pdf.fonttype": 42, "savefig.facecolor": "white",
})


def profile(data):
    rows = []
    for field, values in data.items():
        frequencies = values.value_counts()
        modes = frequencies[frequencies.eq(frequencies.max())]
        rows.append({
            "field": field, "dtype": str(values.dtype),
            "role": "target" if field == TARGET else "predictor",
            "nonmissing": values.count(), "distinct": values.nunique(),
            "missing": values.isna().sum(), "missing_pct": 100 * values.isna().mean(),
            "mode": " | ".join(map(str, modes.index)),
            "mode_count": int(modes.iloc[0]) if len(modes) else 0,
        })
    return pd.DataFrame(rows)


def group_labels(data):
    return {
        "Study hours": pd.cut(data["Hours_Studied"], [-np.inf, 15, 25, np.inf],
                              labels=GROUPS["Study hours"], right=False),
        "Attendance": pd.cut(data["Attendance"], [-np.inf, 70, 85, np.inf],
                              labels=GROUPS["Attendance"], right=False),
        "Resources": pd.Categorical(data["Access_to_Resources"], GROUPS["Resources"],
                                    ordered=True),
    }


def training_groups(train):
    return pd.concat([
        train.groupby(labels, observed=False)[TARGET].agg(
            n="size", mean="mean", median="median",
            q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75)
        ).rename_axis("group").reset_index().assign(dimension=dimension)
        for dimension, labels in group_labels(train).items()
    ], ignore_index=True)


def preprocess(features):
    numeric = features.select_dtypes(include="number").columns
    categorical = features.columns.difference(numeric, sort=False)
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("category", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="__MISSING__"),
            OneHotEncoder(handle_unknown="ignore"),
        ), categorical),
    ])


def ridge_search(features):
    return GridSearchCV(
        make_pipeline(preprocess(features), Ridge(solver="lsqr")),
        {"ridge__alpha": ALPHAS},
        cv=KFold(5, shuffle=True, random_state=SEED),
        scoring="neg_mean_absolute_error", error_score="raise",
    )


def fit_models(train):
    x = train.drop(columns=TARGET)
    y = train[TARGET]
    baseline = DummyRegressor(strategy="mean").fit(x, y)
    ridge = ridge_search(x).fit(x, y)
    # Each outer held-out fold is predicted by a search fit on outer-train only.
    oof = cross_val_predict(
        ridge_search(x), x, y, cv=KFold(5, shuffle=True, random_state=SEED + 1)
    )
    oof_error = np.abs(y.to_numpy() - oof)
    scale = make_pipeline(
        preprocess(x),
        RandomForestRegressor(n_estimators=160, min_samples_leaf=40,
                              random_state=SEED, n_jobs=2),
    ).fit(x, oof_error)
    return baseline, ridge, scale, oof_error


def conformal_quantile(scores):
    scores = np.asarray(scores)
    k = ceil((len(scores) + 1) * (1 - MIS_COVERAGE))
    if k > len(scores):
        return k, np.inf
    return k, float(np.partition(scores, k - 1)[k - 1])


def predict_scale(model, features):
    return np.maximum(model.predict(features), SCALE_FLOOR)


def calibrate(ridge, scale, calibration):
    x = calibration.drop(columns=TARGET)
    y = calibration[TARGET].to_numpy()
    absolute_error = np.abs(y - ridge.predict(x))
    local_scale = predict_scale(scale, x)
    k, fixed = conformal_quantile(absolute_error)
    _, adaptive = conformal_quantile(absolute_error / local_scale)
    return {"n_calibration": len(y), "rank": k, "Fixed": fixed, "Adaptive": adaptive}


def predict_test(baseline, ridge, scale, quantiles, test):
    x = test.drop(columns=TARGET)
    pred = x[["Hours_Studied", "Attendance", "Access_to_Resources"]].copy()
    pred.insert(0, "row_id", test.index)
    pred["actual"] = test[TARGET]
    pred["mean_prediction"] = baseline.predict(x)
    pred["ridge_prediction"] = ridge.predict(x)
    pred["ridge_residual"] = pred["actual"] - pred["ridge_prediction"]
    pred["error_scale"] = predict_scale(scale, x)
    for method, halfwidth in {
        "Fixed": quantiles["Fixed"],
        "Adaptive": quantiles["Adaptive"] * pred["error_scale"],
    }.items():
        key = method.lower()
        pred[f"{key}_lower"] = pred["ridge_prediction"] - halfwidth
        pred[f"{key}_upper"] = pred["ridge_prediction"] + halfwidth
        pred[f"{key}_width"] = 2 * halfwidth
        pred[f"{key}_covered"] = pred["actual"].between(
            pred[f"{key}_lower"], pred[f"{key}_upper"], inclusive="both"
        )
    return pred.reset_index(drop=True)


def point_metrics(predictions):
    return pd.DataFrame([
        {"model": name, "n": len(predictions),
         "mae": mean_absolute_error(predictions.actual, predictions[column]),
         "rmse": root_mean_squared_error(predictions.actual, predictions[column]),
         "r2": r2_score(predictions.actual, predictions[column])}
        for name, column in (("Train mean", "mean_prediction"), ("Ridge", "ridge_prediction"))
    ])


def wilson_interval(successes, n):
    if n == 0:
        return np.nan, np.nan
    z = NormalDist().inv_cdf(.975)
    rate = successes / n
    denominator = 1 + z**2 / n
    center = (rate + z**2 / (2 * n)) / denominator
    radius = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / denominator
    return max(0., center - radius), min(1., center + radius)


def interval_metrics(predictions):
    rows = []
    for method in METHODS:
        key = method.lower()
        covered = int(predictions[f"{key}_covered"].sum())
        n = len(predictions)
        lo, hi = wilson_interval(covered, n)
        rows.append({
            "method": method, "covered": covered, "n": n,
            "coverage": covered / n if n else np.nan,
            "wilson_lower": lo, "wilson_upper": hi,
            "mean_width": predictions[f"{key}_width"].mean(),
        })
    return pd.DataFrame(rows)


def subgroup_metrics(predictions):
    return pd.concat([
        interval_metrics(predictions.loc[labels == group]).assign(dimension=dimension, group=group)
        for dimension, labels in group_labels(predictions).items()
        for group in GROUPS[dimension]
    ], ignore_index=True)


def paired_coverage_check(predictions):
    fixed = predictions.fixed_covered
    adaptive = predictions.adaptive_covered
    fixed_only = int((fixed & ~adaptive).sum())
    adaptive_only = int((adaptive & ~fixed).sum())
    discordant = fixed_only + adaptive_only
    return pd.DataFrame([{
        "both_cover": int((fixed & adaptive).sum()),
        "fixed_only": fixed_only, "adaptive_only": adaptive_only,
        "neither_covers": int((~fixed & ~adaptive).sum()),
        "two_sided_exact_mcnemar_p": (
            binomtest(adaptive_only, discordant, p=.5).pvalue if discordant else 1.
        ),
    }])


def save_figure(fig, name):
    for extension in ("pdf", "png"):
        fig.savefig(Path("figures") / f"{name}.{extension}", dpi=165,
                    bbox_inches="tight", pad_inches=.13)
    plt.close(fig)


def plot_raw_scores(raw):
    fig, (ax, box) = plt.subplots(
        2, 1, sharex=True, figsize=(7.2, 3.25),
        gridspec_kw={"height_ratios": [4, 1]}, layout="constrained"
    )
    scores = raw[TARGET]
    ax.hist(scores, bins=np.arange(scores.min() - .5, scores.max() + 1.5),
            color=COLORS["blue"], edgecolor="white", linewidth=.4)
    ax.set(yscale="log", ylabel="Records (log scale)", title=f"Raw exam scores (n = {len(raw):,})")
    ax.annotate("101 points (n = 1)", (101, 1), (88, 45), color=COLORS["tail"],
                arrowprops={"arrowstyle": "->", "color": COLORS["tail"]})
    box.boxplot(scores, orientation="horizontal", widths=.6, patch_artist=True,
                boxprops={"facecolor": "#DFEFF4", "edgecolor": COLORS["blue"]},
                flierprops={"markersize": 2.5, "markeredgecolor": COLORS["blue"]})
    box.scatter([101], [1], color=COLORS["tail"], zorder=5, s=24)
    box.set(xlabel="Exam score (points)", yticks=[], xlim=(53, 104))
    box.spines["left"].set_visible(False)
    save_figure(fig, "raw_score_distribution")


def plot_missing(table):
    missing = table[table.missing.gt(0)].sort_values("missing").copy()
    labels = missing.field.str.replace("_", " ")
    fig, ax = plt.subplots(figsize=(6.9, 2.55), layout="constrained")
    ax.barh(labels, missing.missing_pct, color=COLORS["blue"], height=.5)
    for i, row in enumerate(missing.itertuples()):
        ax.text(row.missing_pct + .035, i, f"{row.missing} ({row.missing_pct:.2f}%)", va="center")
    ax.set(xlabel="Share of 6,607 records (%)", xlim=(0, 1.82), title="Missing values in the raw CSV")
    ax.grid(axis="x", alpha=.22)
    ax.set_axisbelow(True)
    save_figure(fig, "raw_missing")


def plot_correlations(corr):
    corr = corr.rename(index=DISPLAY_NAMES, columns=DISPLAY_NAMES)
    fig, ax = plt.subplots(figsize=(6.7, 4.2), layout="constrained")
    chart = ax.imshow(corr, cmap="RdBu_r", norm=TwoSlopeNorm(0, -1, 1))
    for i in range(len(corr)):
        for j in range(len(corr)):
            value = corr.iat[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(value) >= .65 else COLORS["ink"])
    ax.set(xticks=range(len(corr)), yticks=range(len(corr)), yticklabels=corr.index,
           title="Pearson correlations on train")
    ax.set_xticklabels(corr.columns, rotation=35, ha="right")
    fig.colorbar(chart, ax=ax, label="Pearson r", ticks=[-1, -.5, 0, .5, 1], shrink=.85)
    save_figure(fig, "train_correlation")


def plot_train_groups(train):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10.7, 3.5), layout="constrained")
    for ax, (dimension, labels) in zip(axes, group_labels(train).items()):
        values = [train.loc[labels == label, TARGET] for label in GROUPS[dimension]]
        boxes = ax.boxplot(values, patch_artist=True, widths=.47,
                           boxprops={"edgecolor": COLORS["blue"], "facecolor": "#DFEFF4"},
                           medianprops={"color": COLORS["ink"], "linewidth": 2},
                           flierprops={"markersize": 2.1, "alpha": .45,
                                       "markeredgecolor": COLORS["tail"]})
        ax.scatter(range(1, 4), [v.mean() for v in values], marker="D", s=23,
                   color=COLORS["violet"], zorder=4)
        ax.set(xticks=range(1, 4), xticklabels=[
            f"{label}\nn={len(v):,}" for label, v in zip(GROUPS[dimension], values)
        ], title=dimension + (" (h/week)" if dimension == "Study hours" else ""),
               ylim=(52, 104))
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Exam score (points)")
    fig.suptitle("Exam score by group on train", color=COLORS["ink"], fontweight="bold")
    fig.legend([Line2D([], [], color=COLORS["ink"], lw=2),
                Line2D([], [], marker="D", color=COLORS["violet"], ls="none", ms=5)],
               ["Median", "Mean"], loc="outside lower center", ncols=2, frameon=False)
    save_figure(fig, "train_score_groups")


def plot_pipeline(train_n, cal_n, test_n):
    fig, ax = plt.subplots(figsize=(10.6, 3.55))
    ax.set(xlim=(0, 12), ylim=(0, 4.15))
    ax.axis("off")
    cards = [
        (0.20, "TRAIN", train_n, "Explore score patterns\nSelect Ridge penalty by CV\nFit Ridge and error scale"),
        (4.25, "CALIBRATION", cal_n, "Compare actual vs. predicted\nRank absolute / scaled errors\nSet two interval cutoffs"),
        (8.30, "TEST", test_n, "Apply frozen cutoffs\nCheck point errors\nCompare coverage and width"),
    ]
    for x, title, count, content in cards:
        ax.add_patch(Rectangle(
            (x - .08, .77), 3.66, 2.71, fill=False, edgecolor="black", linewidth=1.0,
        ))
        ax.text(x + .22, 3.05, f"{title}  n={count:,}", weight="bold", color=COLORS["ink"])
        ax.text(x + .22, 2.65, content, va="top", linespacing=1.65, color=COLORS["ink"])
    for x in (3.78, 7.83):
        ax.annotate("", (x + .43, 2.1), (x, 2.1),
                    arrowprops={"arrowstyle": "-|>", "color": COLORS["violet"], "lw": 1.6})
    ax.text(6, .28, "Fixed uses one half-width. Adaptive scales it per observation.",
            ha="center", color=COLORS["ink"], weight="bold")
    save_figure(fig, "technique_pipeline")


def plot_diagnostics(pred):
    fig, axes = plt.subplots(1, 2, figsize=(9.9, 3.45), layout="constrained")
    x, y = pred.ridge_prediction, pred.actual
    left, right = axes
    left.scatter(x, y, s=11, alpha=.25, color=COLORS["blue"], edgecolors="none")
    left.plot([54, 100], [54, 100], ls="--", color=COLORS["ink"], lw=1, label="Perfect prediction")
    left.set(xlabel="Ridge prediction (points)", ylabel="Actual score (points)",
             xlim=(54, 100), ylim=(54, 100), title="Actual versus predicted")
    left.set_aspect("equal", adjustable="box")
    left.legend(loc="upper left", frameon=False, fontsize=9)
    right.scatter(x, pred.ridge_residual, s=11, alpha=.26,
                  color=COLORS["blue"], edgecolors="none")
    right.axhline(0, ls="--", color=COLORS["ink"], lw=1)
    right.set(xlabel="Ridge prediction (points)", ylabel="Actual minus predicted (points)",
              title="Residuals on test")
    save_figure(fig, "test_diagnostics")


def coverage_axis(ax, values, centers, limits):
    for offset, (method, color) in enumerate(METHODS.items()):
        rows = values[values.method.eq(method)]
        rate, lower, upper = (100 * rows[c].to_numpy()
                              for c in ("coverage", "wilson_lower", "wilson_upper"))
        ax.errorbar(rate, np.asarray(centers) + (offset - .5) * .26,
                    xerr=np.vstack([rate - lower, upper - rate]), fmt="o" if offset == 0 else "D",
                    color=color, capsize=2.5, lw=1.4, markersize=4.6, label=method)
    ax.axvline(90, color="#747C84", ls="--", linewidth=1.2)
    ax.set(xlim=limits, xlabel="Coverage (%) with Wilson 95% CI")
    ax.grid(axis="x", alpha=.22)
    ax.set_axisbelow(True)


def plot_intervals(overall, groups):
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 2.8), layout="constrained",
                             gridspec_kw={"width_ratios": [1.35, 1]})
    fig.suptitle(f"Overall interval performance on test (n = {overall.n.iloc[0]:,})",
                 fontweight="bold", color=COLORS["ink"])
    left, right = axes
    coverage_axis(left, overall, [0], (85, 95))
    left.set(yticks=[], ylim=(-.65, .65))
    left.legend(loc="upper left", frameon=False, fontsize=9)
    left.text(90.13, -.56, "90% target", fontsize=9, color="#535F6B")
    widths = overall.mean_width.to_numpy()
    right.barh([0, 1], widths, color=list(METHODS.values()), height=.43)
    right.set(yticks=[0, 1], yticklabels=list(METHODS), xlim=(0, 1.25 * max(widths)),
              xlabel="Mean interval width (points)")
    right.invert_yaxis()
    for i, width in enumerate(widths):
        right.text(width + .06, i, f"{width:.2f}", va="center")
    save_figure(fig, "test_interval_comparison")

    for frame, name, title, positions in (
        (groups, "test_subgroups", "Coverage and width across test subgroups",
         [0, 1, 2, 3.55, 4.55, 5.55, 7.1, 8.1, 9.1]),
        (groups[groups.dimension.eq("Study hours")], "test_study_hours",
         "Coverage and width by study hours on test", [0, 1, 2]),
    ):
        first = frame[frame.method.eq("Fixed")]
        labels = [f"{r.dimension} {r.group}  (n={r.n:,})" for r in first.itertuples()]
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.2, 3.1 if len(first) == 3 else 5.4),
                                 layout="constrained", gridspec_kw={"width_ratios": [1.35, 1]})
        fig.suptitle(title, fontweight="bold", color=COLORS["ink"])
        left, right = axes
        limits = (min(82, np.floor(frame.wilson_lower.min() * 100) - 1),
                  min(100, max(97, np.ceil(frame.wilson_upper.max() * 100) + 1)))
        coverage_axis(left, frame, positions, limits)
        left.set(yticks=positions, yticklabels=labels,
                 ylim=(max(positions) + .60, -.72))
        for offset, (method, color) in enumerate(METHODS.items()):
            rows = frame[frame.method.eq(method)]
            right.barh(np.asarray(positions) + (offset - .5) * .28, rows.mean_width,
                       height=.23, color=color, label=method)
        right.set(xlabel="Mean width (points)", xlim=(0, 1.13 * frame.mean_width.max()))
        right.grid(axis="x", alpha=.22)
        right.set_axisbelow(True)
        handles, labels = right.get_legend_handles_labels()
        handles.append(Line2D([], [], color="#747C84", ls="--", lw=1.2))
        labels.append("90% target")
        fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
        save_figure(fig, name)


def plot_demo(row, stem="demo_intervals"):
    fig, ax = plt.subplots(figsize=(7.2, 2.45), layout="constrained")
    for y, (method, color) in enumerate(METHODS.items()):
        key = method.lower()
        lower, upper = row[f"{key}_lower"], row[f"{key}_upper"]
        ax.hlines(y, lower, upper, color=color, lw=5)
        ax.scatter([lower, upper], [y, y], color=color, marker="|", s=130)
        ax.scatter(row.ridge_prediction, y, color="white", edgecolors=color, s=53, zorder=4)
    ax.axvline(row.actual, color=COLORS["tail"], ls="--", lw=1.6)
    ax.set(yticks=[0, 1], yticklabels=list(METHODS), ylim=(1.65, -.48),
           xlabel="Exam score (points)")
    ax.legend(handles=[
        Line2D([], [], color="white", marker="o", markeredgecolor=COLORS["blue"],
               label=f"Ridge {row.ridge_prediction:.2f}"),
        Line2D([], [], color=COLORS["tail"], ls="--", label=f"Actual {row.actual:g}"),
    ], loc="upper right", frameon=False, ncols=2, fontsize=9)
    ax.grid(axis="x", alpha=.2)
    save_figure(fig, stem)

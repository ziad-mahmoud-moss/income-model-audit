from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
    ConfusionMatrixDisplay,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

ROOT = Path(__file__).resolve().parent
COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income",
]
NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = ["workclass", "marital_status", "occupation", "relationship", "native_country"]
FEATURES = NUMERIC + CATEGORICAL


def load_data():
    frames = []
    for filename in ["adult.data", "adult.test"]:
        frame = pd.read_csv(
            ROOT / "data" / filename, names=COLUMNS, skipinitialspace=True,
            na_values="?", comment="|",
        )
        frame["income"] = frame["income"].str.strip().str.rstrip(".")
        if not frame["income"].isin(["<=50K", ">50K"]).all():
            raise ValueError(f"Unexpected income label in {filename}")
        frame["target"] = frame["income"].eq(">50K").astype(int)
        frame["row_id"] = np.arange(1, len(frame) + 1)
        frames.append(frame)
    return frames


def make_model(max_depth=4, min_samples_leaf=100):
    numeric_steps = SimpleImputer(strategy="median")
    categorical_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric_steps, NUMERIC),
        ("categorical", categorical_steps, CATEGORICAL),
    ])
    return Pipeline([
        ("preprocessing", preprocessing),
        ("tree", DecisionTreeClassifier(
            max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=42,
        )),
    ])


def get_scores(actual, probabilities, threshold):
    actual = np.asarray(actual)
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(actual, predictions)),
        "precision": float(precision_score(actual, predictions, zero_division=0)),
        "recall": float(recall_score(actual, predictions, zero_division=0)),
        "f1": float(f1_score(actual, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, probabilities)),
        "pr_auc": float(average_precision_score(actual, probabilities)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def group_metrics(frame, probabilities, threshold):
    table = frame[["sex", "race", "target"]].reset_index(drop=True).copy()
    table["prediction"] = (np.asarray(probabilities) >= threshold).astype(int)
    rows = []
    for attribute in ["sex", "race"]:
        for group, part in table.groupby(attribute, dropna=False):
            tn, fp, fn, tp = confusion_matrix(
                part["target"], part["prediction"], labels=[0, 1],
            ).ravel()
            positives, negatives = int(tp + fn), int(tn + fp)
            recall = float(tp / positives) if positives else np.nan
            rows.append({
                "attribute": attribute, "group": group, "n": len(part),
                "actual_positive": positives, "actual_negative": negatives,
                "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                "recall": recall,
                "false_negative_rate": float(fn / positives) if positives else np.nan,
                "false_positive_rate": float(fp / negatives) if negatives else np.nan,
                "selection_rate": float(part["prediction"].mean()),
                "small_denominator": positives < 30 or negatives < 30,
            })
    return pd.DataFrame(rows)


def explain_row(model, row, threshold):
    preprocessing = model.named_steps["preprocessing"]
    tree = model.named_steps["tree"]
    values = preprocessing.transform(row)
    names = preprocessing.get_feature_names_out()
    rules = []
    for node in tree.decision_path(values).indices:
        feature = tree.tree_.feature[node]
        if feature < 0:
            continue
        value = float(values[0, feature])
        boundary = float(tree.tree_.threshold[node])
        operator = "<=" if value <= boundary else ">"
        name = names[feature].split("__", 1)[-1]
        rules.append(f"{name} = {value:g}; follow {name} {operator} {boundary:.3g}")
    probability = float(model.predict_proba(row)[0, 1])
    return {
        "rules": rules, "leaf_positive_fraction": probability,
        "threshold": float(threshold),
        "prediction": int(probability >= threshold),
    }


def save_figures(model, test, probabilities, threshold, importance, thresholds, groups, folder):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    navy, amber = "#23364D", "#C68A38"

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        test["target"], probabilities >= threshold, labels=[0, 1],
        display_labels=["<=50K", ">50K"], cmap="Blues", colorbar=False, ax=ax,
    )
    ax.set_title(f"Test confusion matrix | threshold {threshold:.2f}")
    fig.tight_layout()
    fig.savefig(folder / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    ordered = importance.sort_values("mean_auc_drop")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(ordered["feature"], ordered["mean_auc_drop"], xerr=ordered["std_auc_drop"], color=navy)
    ax.set_xlabel("Drop in validation ROC-AUC after shuffling")
    ax.set_title("Permutation importance | 5 repeats")
    fig.tight_layout()
    fig.savefig(folder / "feature_importance.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for metric, color in [("precision", navy), ("recall", amber), ("f1", "#49877E")]:
        ax.plot(thresholds["threshold"], thresholds[metric], marker="o", label=metric, color=color)
    ax.axvline(threshold, color="gray", linestyle="--", linewidth=1)
    ax.set(xlabel="Decision threshold", ylabel="Validation score", ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "threshold_comparison.png", dpi=160)
    plt.close(fig)

    for attribute in ["sex", "race"]:
        part = groups.loc[groups["attribute"].eq(attribute)]
        plot = part.set_index("group")[["false_positive_rate", "false_negative_rate", "recall"]]
        ax = plot.plot.bar(figsize=(10, 5), color=[navy, amber, "#49877E"], rot=15)
        ax.set(title=f"Test error rates by {attribute} | threshold {threshold:.2f}", ylabel="Rate", ylim=(0, 1), xlabel="")
        ax.figure.tight_layout()
        ax.figure.savefig(folder / f"{attribute}_error_rates.png", dpi=160)
        plt.close(ax.figure)

    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(
        model.named_steps["tree"],
        feature_names=[x.split("__", 1)[-1] for x in model.named_steps["preprocessing"].get_feature_names_out()],
        class_names=["<=50K", ">50K"], filled=True, rounded=True,
        proportion=False, precision=2, fontsize=8, ax=ax,
    )
    ax.set_title("Decision tree | labels show the majority class at threshold 0.50")
    fig.tight_layout()
    fig.savefig(folder / "decision_tree.png", dpi=160)
    plt.close(fig)


def write_report(summary, importance, group_comparison, examples, folder):
    default = summary["test_default"]
    selected = summary["test_selected"]
    strongest = importance.sort_values("mean_auc_drop", ascending=False).iloc[0]
    lines = [
        "# Income model audit", "",
        "A small decision tree fitted on historical Adult Census Income data.", "",
        "## Setup", "",
        f"Training rows: {summary['split']['train']:,}; validation rows: {summary['split']['validation']:,}; test rows: {summary['split']['test']:,}.",
        "The supplied training/test assignment is preserved. Identical full training records are grouped when splitting training from validation.",
        "Preprocessing is fitted on the training portion only. The fitted tree is not retrained after threshold selection.",
        "Sex and race are retained for auditing and excluded from predictors. The survey weight (fnlwgt) and redundant education text are also excluded.",
        "All metrics are unweighted, record-level estimates; they are not population estimates.", "",
        "## Held-out results", "",
        "| Metric | Default threshold 0.50 | Validation-selected threshold |",
        "| --- | ---: | ---: |",
    ]
    for name in ["threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        lines.append(f"| {name} | {default[name]:.4f} | {selected[name]:.4f} |")
    lines.extend([
        "", f"The selected global threshold is {selected['threshold']:.2f}, chosen by validation F1 over the fixed grid 0.10 to 0.90 in steps of 0.05. Ties favor the threshold closest to 0.50.",
        "ROC-AUC and average precision use scores and therefore do not change when only the decision threshold changes. PR-AUC here means average precision.", "",
        "## Explanations", "",
        f"The largest validation ROC-AUC drop after permutation was for **{strongest['feature']}** ({strongest['mean_auc_drop']:.4f}).",
        "Permutation importance describes reliance by this fitted model. Correlated features can share importance; it is not a causal estimate.",
        "Selected test examples are inspected only after evaluation and do not affect training or selection.", "",
    ])
    for example in examples:
        lines.extend([
            f"### {example['outcome']} example: adult.test row {example['row_id']}", "",
            f"Actual: {example['actual']}; prediction: {example['prediction']}; leaf positive fraction: {example['leaf_positive_fraction']:.3f}.", "",
        ])
        lines.extend(f"- {rule}" for rule in example["rules"])
        lines.append("")
    lines.extend(["## Group audit", "", "Rows marked small_denominator have fewer than 30 actual positives or negatives; their rates are especially unstable.", ""])
    for attribute in ["sex", "race"]:
        part = group_comparison.loc[group_comparison["attribute"].eq(attribute)]
        for _, row in part.iterrows():
            lines.append(
                f"- {attribute} / {row['group']} (n={row['n']}): FPR {row['false_positive_rate_default']:.3f} → {row['false_positive_rate_selected']:.3f}; "
                f"FNR {row['false_negative_rate_default']:.3f} → {row['false_negative_rate_selected']:.3f}; "
                f"recall {row['recall_default']:.3f} → {row['recall_selected']:.3f}."
            )
    lines.extend([
        "", "These are descriptive comparisons, not proof of fairness or unfairness. Removing sex and race alone does not remove proxies such as relationship, occupation, and marital status. Small groups and different outcome prevalence affect interpretation; confidence intervals and intersectional audits are outside this small exercise.", "",
        "## Data limits", "",
        f"Exact full-record duplicates within the supplied training file: {summary['data_checks']['duplicate_train_rows']}; within the supplied test file: {summary['data_checks']['duplicate_test_rows']}.",
        f"Test records identical to a complete record in the supplied training file: {summary['data_checks']['test_rows_seen_in_original_train']}. The official split is retained, so this benchmark is not a guarantee of unique-person separation.",
        "The data is historical and not representative of current incomes. No person identifier is available. A positive label means reported income above $50K, not merit, eligibility, or ability.",
        "This educational analysis does not justify real employment, lending, or eligibility decisions.", "",
        "## Source", "",
        "Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20. CC BY 4.0.", "",
    ])
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")

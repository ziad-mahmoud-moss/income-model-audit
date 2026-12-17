"""Run the same experiment as income_model_audit.ipynb."""

def run():
    from pathlib import Path
    import hashlib
    import json
    import platform
    import joblib
    import numpy as np
    import pandas as pd
    import sklearn
    from IPython.display import display, Image
    from sklearn.dummy import DummyClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import GroupShuffleSplit

    from audit import (
        ROOT, COLUMNS, FEATURES, load_data, make_model, get_scores,
        group_metrics, explain_row, save_figures, write_report,
    )

    OUTPUTS = ROOT / "outputs"
    MODELS = ROOT / "models"
    OUTPUTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    SEED = 42
    MAX_DEPTH = 4
    MIN_SAMPLES_LEAF = 100
    print("Project:", ROOT.name)

    development, test = load_data()
    print("Original training file:", development.shape)
    print("Original test file:", test.shape)
    display(development.head())
    display(development[COLUMNS].isna().sum().rename("missing_training_values").to_frame())

    train_record_hashes = pd.util.hash_pandas_object(development[COLUMNS], index=False)
    test_record_hashes = pd.util.hash_pandas_object(test[COLUMNS], index=False)
    data_checks = {
        "duplicate_train_rows": int(development[COLUMNS].duplicated().sum()),
        "duplicate_test_rows": int(test[COLUMNS].duplicated().sum()),
        "test_rows_seen_in_original_train": int(test_record_hashes.isin(train_record_hashes).sum()),
    }
    print("Exact-record checks:", data_checks)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_index, validation_index = next(splitter.split(development, groups=train_record_hashes))
    train = development.iloc[train_index].copy()
    validation = development.iloc[validation_index].copy()

    split_summary = pd.DataFrame([
        {"split": name, "rows": len(frame), "positive_rate": frame["target"].mean()}
        for name, frame in [("train", train), ("validation", validation), ("test", test)]
    ])
    display(split_summary)

    X_train, y_train = train[FEATURES], train["target"]
    X_validation, y_validation = validation[FEATURES], validation["target"]

    model = make_model(max_depth=MAX_DEPTH, min_samples_leaf=MIN_SAMPLES_LEAF)
    model.fit(X_train, y_train)

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    validation_probability = model.predict_proba(X_validation)[:, 1]
    development_metrics = pd.DataFrame([
        {"model": "Majority baseline", "split": "validation", **get_scores(y_validation, baseline.predict_proba(X_validation)[:, 1], 0.5)},
        {"model": "Decision tree", "split": "train", **get_scores(y_train, model.predict_proba(X_train)[:, 1], 0.5)},
        {"model": "Decision tree", "split": "validation", **get_scores(y_validation, validation_probability, 0.5)},
    ])
    display(development_metrics[["model", "split", "accuracy", "precision", "recall", "f1", "roc_auc"]])
    print("Tree depth:", model.named_steps["tree"].get_depth())
    print("Leaves:", model.named_steps["tree"].get_n_leaves())

    thresholds = pd.DataFrame([
        get_scores(y_validation, validation_probability, float(value))
        for value in np.round(np.arange(0.10, 0.901, 0.05), 2)
    ])
    thresholds["distance_from_default"] = (thresholds["threshold"] - 0.5).abs()
    selected_threshold = float(thresholds.sort_values(
        ["f1", "distance_from_default", "threshold"], ascending=[False, True, True],
    ).iloc[0]["threshold"])
    thresholds = thresholds.drop(columns="distance_from_default")
    display(thresholds[["threshold", "precision", "recall", "f1"]].round(4))
    print("Validation-selected threshold:", selected_threshold)

    permutation = permutation_importance(
        model, X_validation, y_validation, scoring="roc_auc",
        n_repeats=5, random_state=SEED, n_jobs=1,
    )
    importance = pd.DataFrame({
        "feature": FEATURES,
        "mean_auc_drop": permutation.importances_mean,
        "std_auc_drop": permutation.importances_std,
    }).sort_values("mean_auc_drop", ascending=False)
    display(importance.round(4))

    test_probability = model.predict_proba(test[FEATURES])[:, 1]
    default_metrics = get_scores(test["target"], test_probability, 0.5)
    selected_metrics = get_scores(test["target"], test_probability, selected_threshold)
    test_metrics = pd.DataFrame([
        {"setting": "default", **default_metrics},
        {"setting": "validation_selected", **selected_metrics},
    ])
    display(test_metrics.round(4))

    groups_default = group_metrics(test, test_probability, 0.5)
    groups_selected = group_metrics(test, test_probability, selected_threshold)
    keys = ["attribute", "group", "n", "actual_positive", "actual_negative", "small_denominator"]
    group_comparison = groups_default.merge(groups_selected, on=keys, suffixes=("_default", "_selected"))
    display(groups_selected[[
        "attribute", "group", "n", "actual_positive", "actual_negative",
        "false_positive_rate", "false_negative_rate", "recall", "small_denominator",
    ]].round(4))

    examples = []
    predictions = (test_probability >= selected_threshold).astype(int)
    for outcome, actual, predicted in [("TP", 1, 1), ("FP", 0, 1), ("FN", 1, 0), ("TN", 0, 0)]:
        positions = np.flatnonzero((test["target"].to_numpy() == actual) & (predictions == predicted))
        if len(positions):
            position = int(positions[0])
            example = explain_row(model, test.iloc[[position]][FEATURES], selected_threshold)
            example.update(outcome=outcome, row_id=int(test.iloc[position]["row_id"]), actual=actual)
            examples.append(example)
            print(outcome, "| test row", example["row_id"], "| leaf fraction", round(example["leaf_positive_fraction"], 3))
            for rule in example["rules"]:
                print("  ", rule)

    split_rows = pd.concat([
        frame[["row_id"]].assign(source_file=source, split=name)
        for name, frame, source in [
            ("train", train, "adult.data"),
            ("validation", validation, "adult.data"),
            ("test", test, "adult.test"),
        ]
    ], ignore_index=True)
    split_rows.to_csv(OUTPUTS / "data_splits.csv", index=False)
    development_metrics.to_csv(OUTPUTS / "development_metrics.csv", index=False)
    thresholds.to_csv(OUTPUTS / "validation_thresholds.csv", index=False)
    importance.to_csv(OUTPUTS / "permutation_importance.csv", index=False)
    test_metrics.to_csv(OUTPUTS / "test_metrics.csv", index=False)
    groups_default.to_csv(OUTPUTS / "group_metrics_default.csv", index=False)
    groups_selected.to_csv(OUTPUTS / "group_metrics_selected.csv", index=False)
    group_comparison.to_csv(OUTPUTS / "group_threshold_comparison.csv", index=False)

    prediction_table = test[["row_id", "sex", "race", "target"]].copy()
    prediction_table["score"] = test_probability
    prediction_table["prediction_default"] = (test_probability >= 0.5).astype(int)
    prediction_table["prediction_selected"] = predictions
    prediction_table.to_csv(OUTPUTS / "test_predictions.csv", index=False)

    joblib.dump(model, MODELS / "income_tree.joblib")
    summary = {
        "model": "DecisionTreeClassifier",
        "parameters": {"max_depth": MAX_DEPTH, "min_samples_leaf": MIN_SAMPLES_LEAF, "random_state": SEED},
        "features": FEATURES,
        "positive_class": "income >50K",
        "split": {"train": len(train), "validation": len(validation), "test": len(test)},
        "split_method": "Provided train/test files; GroupShuffleSplit on exact full training records for validation",
        "selected_threshold": selected_threshold,
        "threshold_selection": "Highest validation F1 on 0.10:0.05:0.90; ties closest to 0.50 then lower threshold",
        "test_default": default_metrics,
        "test_selected": selected_metrics,
        "data_checks": data_checks,
        "data_files": {name: hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest() for name in ["adult.data", "adult.test"]},
        "model_sha256": hashlib.sha256((MODELS / "income_tree.joblib").read_bytes()).hexdigest(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__},
        "limits": [
            "Historical data; not representative of current incomes.",
            "Unweighted record-level metrics, not population estimates.",
            "Official train/test assignment retained; duplicate records may cross that boundary.",
            "Removing sex and race does not remove demographic proxies.",
            "Group metrics are descriptive; small denominators are unstable; no fairness certification.",
            "Educational analysis only; not justified for employment, lending, or eligibility decisions.",
        ],
    }
    (OUTPUTS / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUTPUTS / "prediction_examples.json").write_text(json.dumps(examples, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_figures(model, test, test_probability, selected_threshold, importance, thresholds, groups_selected, OUTPUTS)
    write_report(summary, importance, group_comparison, examples, OUTPUTS)
    print("Saved: model, metrics, group audit, figures, and outputs/report.md")


if __name__ == "__main__":
    run()

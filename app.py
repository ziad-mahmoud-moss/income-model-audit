from pathlib import Path
import json

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"

st.set_page_config(page_title="Income Model Audit", page_icon="📊", layout="wide")
st.title("Income Model Audit")
st.caption("A small decision tree · UCI Adult · Model explanations and group error rates")

if not (OUTPUTS / "summary.json").exists():
    st.info("Run python train.py first to generate the results.")
    st.stop()

summary = json.loads((OUTPUTS / "summary.json").read_text(encoding="utf-8"))
with st.sidebar:
    st.header("Experiment")
    st.write("Decision Tree Classifier")
    st.write("Maximum depth:", summary["parameters"]["max_depth"])
    st.write("Minimum samples per leaf:", summary["parameters"]["min_samples_leaf"])
    setting = st.radio("Saved operating point", ["Validation-selected", "Default 0.50"])
    selected = setting == "Validation-selected"
    st.caption("These controls display saved results; they do not retrain or tune on test data.")
    st.write("Train / validation / test")
    st.json(summary["split"], expanded=True)

point = summary["test_selected"] if selected else summary["test_default"]
columns = st.columns(4)
for column, name in zip(columns, ["accuracy", "precision", "recall", "f1"]):
    column.metric(name.replace("_", " ").title(), f"{point[name]:.1%}")
st.caption(f"Held-out test metrics · threshold {point['threshold']:.2f} · positive class: historical income >50K")

results_tab, explanation_tab, groups_tab = st.tabs(["Results", "Model explanations", "Group audit"])
with results_tab:
    st.subheader("Default and validation-selected thresholds")
    table = pd.read_csv(OUTPUTS / "test_metrics.csv")
    st.dataframe(table, hide_index=True, width="stretch")
    st.write("ROC-AUC and average precision use scores, so they remain unchanged when only the decision threshold changes.")
    a, b = st.columns(2)
    a.image(str(OUTPUTS / "confusion_matrix.png"), caption="Confusion matrix at the validation-selected threshold", width="stretch")
    b.image(str(OUTPUTS / "threshold_comparison.png"), caption="Threshold choice uses validation only", width="stretch")
    st.download_button("Download audit report", (OUTPUTS / "report.md").read_bytes(), file_name="report.md", mime="text/markdown")

with explanation_tab:
    st.image(str(OUTPUTS / "feature_importance.png"), width="stretch")
    st.caption("Validation ROC-AUC drop after shuffling an original feature. This measures model reliance, not causation.")
    with st.expander("View the small tree"):
        st.image(str(OUTPUTS / "decision_tree.png"), width="stretch")
        st.caption("The diagram's class labels use threshold 0.50.")
    examples = json.loads((OUTPUTS / "prediction_examples.json").read_text(encoding="utf-8"))
    choice = st.selectbox("Trace a saved test example", range(len(examples)), format_func=lambda i: f"{examples[i]['outcome']} · test row {examples[i]['row_id']}")
    example = examples[choice]
    st.write(f"Actual class: {example['actual']} · Predicted class: {example['prediction']}")
    st.caption(f"Example predictions below use the validation-selected threshold {example['threshold']:.2f}.")
    for rule in example["rules"]:
        st.code(rule, language=None)
    st.write("Positive fraction in the reached training leaf:", round(example["leaf_positive_fraction"], 3))

with groups_tab:
    attribute = st.selectbox("Audit attribute", ["sex", "race"])
    filename = "group_metrics_selected.csv" if selected else "group_metrics_default.csv"
    groups = pd.read_csv(OUTPUTS / filename)
    groups = groups.loc[groups["attribute"].eq(attribute)]
    st.bar_chart(groups.set_index("group")[["false_positive_rate", "false_negative_rate", "recall"]])
    st.dataframe(groups, hide_index=True, width="stretch")
    st.caption("Check actual-positive and actual-negative counts. small_denominator marks groups with fewer than 30 of either class.")
    st.write("Removing sex and race from predictors does not remove proxies. These are descriptive group differences, not a fairness certification.")

st.divider()
st.caption("Educational analysis of historical data. These results do not justify real employment, lending, or eligibility decisions.")
